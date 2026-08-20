# -*- coding: utf-8 -*-
"""
AI 财报智能解读模块
基于 Gemini API 进行财务数据分析和解读
"""

import os
import json
from typing import Dict, List, Optional
from dataclasses import dataclass
import pandas as pd

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("警告: 未安装 google-genai，将使用模拟模式")


@dataclass
class AnalysisResult:
    """分析结果数据类"""
    health_score: int  # 0-100 健康度评分
    status: str  # 优秀/良好/承压/高风险
    diagnosis: str  # 一句话诊断
    dupont_analysis: Dict  # 杜邦分析
    risk_warnings: List[str]  # 风险预警列表
    insights: List[Dict]  # 其他洞察


class GeminiAnalyzer:
    """Gemini 财报分析器"""

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化分析器
        :param api_key: Gemini API Key，默认从环境变量读取
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.client = None

        if GEMINI_AVAILABLE and self.api_key:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"Gemini 初始化失败: {e}")

    def analyze_financial_health(self, financial_data: Dict) -> AnalysisResult:
        """
        综合财务健康分析
        :param financial_data: 包含所有财务数据的字典
        """
        # 如果没有 API Key 或初始化失败，使用模拟分析
        if not self.client:
            return self._mock_analysis(financial_data)

        try:
            # 构建分析提示
            prompt = self._build_analysis_prompt(financial_data)

            # 调用 Gemini
            response = self.client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=2048,
                    response_mime_type='application/json'
                )
            )

            # 解析结果
            result_json = json.loads(response.text)
            return self._parse_result(result_json)

        except Exception as e:
            print(f"AI分析失败: {e}")
            return self._mock_analysis(financial_data)

    def _build_analysis_prompt(self, data: Dict) -> str:
        """构建分析提示词"""

        profile = data.get('profile', {})
        market = data.get('market', {})
        ratios_list = data.get('ratios', [])
        innovation = data.get('innovation', {})

        # 提取最新比率数据
        latest_ratios = ratios_list[0] if ratios_list else {}

        prompt = f"""
你是一位专业的财报分析专家。请根据以下财务数据，对该公司进行深度分析。

## 公司基本信息
- 公司名称: {profile.get('company_name', '未知')}
- 主营业务: {profile.get('main_business', '未知')}
- 控股股东: {profile.get('controlling_shareholder', '未知')}

## 最新市场数据
- 市盈率(TTM): {market.get('pe_ttm', 0)}
- 市净率: {market.get('pb', 0)}
- 总市值: {market.get('total_cap', 0)}亿

## 最新财务指标
- ROE: {latest_ratios.get('净资产收益率', 0)}%
- 销售净利率: {latest_ratios.get('销售净利率', 0)}%
- 销售毛利率: {latest_ratios.get('销售毛利率', 0)}%
- 每股收益: {latest_ratios.get('每股收益', 0)}
- 每股净资产: {latest_ratios.get('每股净资产', 0)}

## 创新能力
- 研发费用: {innovation.get('rd_expense', 0)}亿
- 研发费用率: {innovation.get('rd_expense_ratio', 0)}%
- 无形资产: {innovation.get('intangible_assets', 0)}亿

## 历史财务数据
{json.dumps(ratios_list[:5], ensure_ascii=False, indent=2)}

请进行以下分析：

1. **健康度评分 (health_score)**: 综合评估0-100分
   - 75分以上为"优秀"
   - 60-75分为"良好"
   - 40-60分为"承压"
   - 40分以下为"高风险"

2. **一句话诊断 (diagnosis)**: 用一句话概括公司整体健康状况，突出核心问题或亮点

3. **杜邦分析 (dupont_analysis)**:
   - roe: ROE数值
   - net_margin: 净利率
   - asset_turnover: 资产周转率（自行估算）
   - equity_multiplier: 权益乘数（自行估算）
   - main_driver: 驱动ROE的主要因素（加杠杆/提利润率/加快周转）

4. **风险预警 (risk_warnings)**: 检测以下风险（数组形式）
   - 市盈率过高（>50）
   - 市净率过高（>10）
   - ROE过低（<5%）
   - 毛利率持续下降
   - 净利率过低（<3%）
   - 研发投入不足（研发费用率<3%）
   - 其他明显异常

请以 JSON 格式返回结果，格式如下：
```json
{{
    "health_score": 75,
    "status": "良好",
    "diagnosis": "公司ROE表现优秀，但毛利率呈下降趋势，需关注成本控制",
    "dupont_analysis": {{
        "roe": 15.5,
        "net_margin": 8.2,
        "asset_turnover": 1.2,
        "equity_multiplier": 1.5,
        "main_driver": "盈利能力提升是主要驱动力"
    }},
    "risk_warnings": ["毛利率持续下降", "研发投入不足"]
}}
```

**重要**:
1. 所有财务指标必须基于提供的数据，严禁编造或猜测
2. 评分要有依据，不可随意赋分
3. 风险预警要具体，不要泛泛而谈
"""

        return prompt

    def _parse_result(self, result: Dict) -> AnalysisResult:
        """解析 AI 返回结果"""
        return AnalysisResult(
            health_score=int(result.get('health_score', 50)),
            status=result.get('status', '未知'),
            diagnosis=result.get('diagnosis', '暂无诊断'),
            dupont_analysis=result.get('dupont_analysis', {}),
            risk_warnings=result.get('risk_warnings', []),
            insights=[]
        )

    def _mock_analysis(self, data: Dict) -> AnalysisResult:
        """模拟分析（当API不可用时）"""
        market = data.get('market', {})
        ratios_list = data.get('ratios', [])
        innovation = data.get('innovation', {})

        latest_ratios = ratios_list[0] if ratios_list else {}
        roe = latest_ratios.get('净资产收益率', 0) or 0
        net_margin = latest_ratios.get('销售净利率', 0) or 0
        gross_margin = latest_ratios.get('销售毛利率', 0) or 0
        rd_ratio = innovation.get('rd_expense_ratio', 0) or 0

        # 简单评分逻辑
        score = 50
        if roe > 15:
            score += 20
        elif roe > 10:
            score += 10
        elif roe < 5:
            score -= 15

        if net_margin > 15:
            score += 15
        elif net_margin > 8:
            score += 8
        elif net_margin < 3:
            score -= 10

        if gross_margin > 30:
            score += 15
        elif gross_margin < 15:
            score -= 10

        if rd_ratio > 5:
            score += 10
        elif rd_ratio < 2:
            score -= 5

        score = max(0, min(100, score))

        # 状态
        if score >= 75:
            status = '优秀'
        elif score >= 60:
            status = '良好'
        elif score >= 40:
            status = '承压'
        else:
            status = '高风险'

        # 风险预警
        risks = []
        if market.get('pe_ttm', 0) > 50:
            risks.append('市盈率过高')
        if market.get('pb', 0) > 10:
            risks.append('市净率过高')
        if roe < 5:
            risks.append('ROE过低')
        if gross_margin < 15:
            risks.append('毛利率偏低')
        if net_margin < 3:
            risks.append('净利率偏低')
        if rd_ratio < 2:
            risks.append('研发投入不足')

        return AnalysisResult(
            health_score=int(score),
            status=status,
            diagnosis=f"综合评分{score}分，{'整体表现良好' if score >= 60 else '存在需关注的问题'}",
            dupont_analysis={
                'roe': roe,
                'net_margin': net_margin,
                'asset_turnover': 0,
                'equity_multiplier': 0,
                'main_driver': '暂无详细分析'
            },
            risk_warnings=risks,
            insights=[]
        )


# 测试
if __name__ == "__main__":
    analyzer = GeminiAnalyzer()
    test_data = {
        'profile': {'company_name': '测试公司'},
        'market': {'pe_ttm': 20, 'pb': 2},
        'ratios': [
            {'净资产收益率': 15, '销售净利率': 8, '销售毛利率': 30}
        ],
        'innovation': {'rd_expense_ratio': 5}
    }
    result = analyzer.analyze_financial_health(test_data)
    print(result)
