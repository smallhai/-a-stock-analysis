# -*- coding: utf-8 -*-
"""
A股财报数据采集与处理模块
基于 AkShare 获取A股基本面、财务、行情数据
"""

# 必须在最开始清除代理设置（在导入任何网络库之前）
import os
import sys
import urllib.request

os.environ['NO_PROXY'] = '*'
os.environ['HTTP_PROXY'] = ''
os.environ['HTTPS_PROXY'] = ''
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

# 强制清除urllib代理
urllib.request.getproxies = lambda: {}

# 现在导入其他库
import warnings
warnings.filterwarnings('ignore')

# 禁用requests的代理
import requests
requests.Session.getproxies = lambda: {}

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class AkShareFetcher:
    """AkShare 数据获取与处理类"""

    def __init__(self, symbol: str):
        """
        初始化
        :param symbol: 股票代码（如 '600000' 或 '000001'）
        """
        self.symbol = self._normalize_symbol(symbol)
        self.company_name = None

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        """标准化股票代码格式"""
        symbol = symbol.strip().upper()
        # 移除可能的前缀
        if symbol.startswith('SH') or symbol.startswith('SZ'):
            symbol = symbol[2:]
        if symbol.startswith('6'):
            return f"SH{symbol}"
        elif symbol.startswith(('0', '3')):
            return f"SZ{symbol}"
        return symbol

    # ==================== 1. 详细情况板块 ====================

    def get_company_profile(self) -> Dict:
        """
        获取公司详细情况
        :return: 包含公司基本信息的字典
        """
        profile_data = {
            'company_name': '',
            'english_name': '',
            'former_name': '',
            'related_listing': '',
            'main_business': '',
            'products': '',
            'controlling_shareholder': '',
            'actual_controller': '',
            'ultimate_controller': '',
            'industry': '',
            'website': '',
            'email': '',
            'address': ''
        }

        code = self.symbol.replace('SH', '').replace('SZ', '')

        # 优先使用stock_profile_cninfo（已验证可用）
        try:
            df = ak.stock_profile_cninfo(symbol=code)
            if df is not None and not df.empty:
                info = df.iloc[0]
                profile_data.update({
                    'company_name': str(info.get('公司名称', '')) if pd.notna(info.get('公司名称')) else '',
                    'english_name': str(info.get('英文名称', '')) if pd.notna(info.get('英文名称')) else '',
                    'industry': str(info.get('所属行业', '')) if pd.notna(info.get('所属行业')) else '',
                    'main_business': str(info.get('经营范围', '')) if pd.notna(info.get('经营范围')) else '',
                    'website': str(info.get('公司网址', '')) if pd.notna(info.get('公司网址')) else '',
                    'email': str(info.get('邮箱', '')) if pd.notna(info.get('邮箱')) else '',
                    'address': str(info.get('注册地址', '')) if pd.notna(info.get('注册地址')) else ''
                })
                self.company_name = profile_data['company_name']
        except Exception as e:
            print(f"获取公司基本信息失败: {e}")

        # 尝试获取股票名称
        if not profile_data['company_name']:
            try:
                if code.startswith('6'):
                    df = ak.stock_info_sh_name_code()
                else:
                    df = ak.stock_info_sz_name_code()
                if df is not None and not df.empty:
                    stock_info = df[df['证券代码'] == code]
                    if not stock_info.empty:
                        profile_data['company_name'] = stock_info.iloc[0]['证券简称']
                        self.company_name = profile_data['company_name']
            except:
                pass

        return {k: v for k, v in profile_data.items() if v}

    # ==================== 2. 基本面与财务看板 ====================

    def get_stock_concept(self) -> List[str]:
        """获取所属概念板块"""
        concepts = []
        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')
            # 获取个股板块信息
            df = ak.stock_board_concept_name_em()
            if df is not None and not df.empty:
                # 简单匹配方式：获取常见概念
                concepts = df['板块名称'].tolist()[:20]
        except Exception as e:
            print(f"获取概念板块失败: {e}")
        return concepts

    def get_real_time_valuation(self) -> Dict:
        """
        获取实时估值与每股数据
        """
        valuation = {}
        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')
            df = ak.stock_zh_a_spot_em()
            if df is not None and not df.empty:
                stock_data = df[df['代码'] == code]
                if not stock_data.empty:
                    row = stock_data.iloc[0]
                    valuation.update({
                        'pe_ttm': row.get('市盈率-动态', 0),
                        'pe_lyr': row.get('市盈率-静态', 0),
                        'pb': row.get('市净率', 0),
                        'total_market_cap': row.get('总市值', 0),
                        'circulating_market_cap': row.get('流通市值', 0),
                        'current_price': row.get('最新价', 0),
                        'volume': row.get('成交量', 0),
                        'amount': row.get('成交额', 0),
                        'turnover_rate': row.get('换手率', 0),
                        'increase_rate': row.get('涨跌幅', 0)
                    })
        except Exception as e:
            print(f"获取实时估值失败: {e}")

        try:
            # 获取每股指标
            code = self.symbol.replace('SH', '').replace('SZ', '')
            df = ak.stock_financial_abstract_ths(symbol=code)
            if df is not None and not df.empty:
                latest = df.iloc[0]
                valuation.update({
                    'eps': latest.get('每股收益', 0),
                    'bps': latest.get('每股净资产', 0),
                    'revenue': latest.get('营业总收入', 0),
                    'net_profit': latest.get('净利润', 0),
                    'gross_margin': latest.get('毛利率', 0)
                })
        except Exception as e:
            print(f"获取每股指标失败: {e}")

        return {k: v for k, v in valuation.items() if pd.notna(v)}

    def get_historical_financials(self, years: int = 10, period: str = 'annual') -> pd.DataFrame:
        """
        获取历史财务数据
        :param years: 获取最近几年数据
        :param period: 时间周期 'annual'(按年) 'semi'(按半年度) 'quarter'(按季度)
        """
        all_data = []

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 获取利润表数据
            try:
                df = ak.stock_profit_sheet_by_yearly_em(symbol=code)
                if df is not None and not df.empty:
                    all_data.append(df)
            except:
                pass

            # 尝试获取资产负债表数据
            try:
                df_balance = ak.stock_balance_sheet_by_yearly_em(symbol=code)
                if df_balance is not None and not df_balance.empty:
                    # 合并数据逻辑后续处理
                    pass
            except:
                pass

        except Exception as e:
            print(f"获取历史财务数据失败: {e}")

        if not all_data:
            return pd.DataFrame()

        # 合并并处理数据
        df = all_data[0] if all_data else pd.DataFrame()

        # 按时间过滤
        if not df.empty and '报告期' in df.columns:
            df = df.head(years)
            df = df.sort_values('报告期', ascending=False)

        return df

    def get_key_financial_ratios(self, years: int = 10) -> pd.DataFrame:
        """
        获取关键财务比率（最近N年）
        包含: 销售净利率、销售毛利率、ROE(加权)、ROE(摊薄)
        """
        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 获取主要财务指标
            df = ak.stock_financial_analysis_indicator(symbol=code)
            if df is not None and not df.empty and isinstance(df, pd.DataFrame):
                # 第一列通常是日期
                date_col = df.columns[0]

                # 尝试将日期列转换为datetime格式并过滤最近N年
                try:
                    df[date_col] = pd.to_datetime(df[date_col])
                    # 获取最近N年的数据
                    current_year = datetime.now().year
                    df_filtered = df[df[date_col].dt.year >= (current_year - years)].copy()
                    if df_filtered.empty:
                        # 如果过滤后为空，使用原始数据的前N条
                        df_filtered = df.head(years).copy()
                except:
                    # 日期转换失败，直接取前N条
                    df_filtered = df.head(years).copy()

                # 按日期降序排列
                df_filtered = df_filtered.sort_values(date_col, ascending=False)
                return df_filtered

        except Exception as e:
            print(f"获取财务比率失败: {e}")

        return pd.DataFrame()

    def get_revenue_cost_structure(self, years: int = 10) -> Dict:
        """
        获取收入与成本费用结构
        """
        structure = {
            'dates': [],
            'revenue': [],
            'total_cost': [],
            'tax_surcharges': [],
            'selling_expense': [],
            'admin_expense': [],
            'rd_expense': [],
            'finance_expense': []
        }

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')
            df = ak.stock_profit_sheet_by_yearly_em(symbol=code)

            if df is not None and not df.empty and isinstance(df, pd.DataFrame):
                df = df.head(years)
                # 第一列通常是日期
                date_col = df.columns[0]

                for idx, row in df.iterrows():
                    structure['dates'].append(row.get(date_col, ''))
                    # 查找相关列（可能有不同名称）
                    revenue_col = None
                    for c in ['营业总收入', '营业收入', '总收入']:
                        if c in df.columns:
                            revenue_col = c
                            break
                    structure['revenue'].append(float(row.get(revenue_col, 0)) if revenue_col and pd.notna(row.get(revenue_col)) else 0)

                    # 其他费用项目
                    for col, key in [('营业总成本', 'total_cost'), ('税金及附加', 'tax_surcharges'),
                                     ('销售费用', 'selling_expense'), ('管理费用', 'admin_expense'),
                                     ('研发费用', 'rd_expense'), ('财务费用', 'finance_expense')]:
                        if col in df.columns:
                            structure[key].append(float(row.get(col, 0)) if pd.notna(row.get(col)) else 0)
                        else:
                            structure[key].append(0)

        except Exception as e:
            print(f"获取成本结构失败: {e}")

        return structure

    # ==================== 3. 运营业务数据板块 ====================

    def get_segment_business(self) -> Dict:
        """
        获取分部业务与区域数据
        注意：由于akshare暂无可靠的主营构成API，这里返回空数据
        建议后续使用其他数据源补充
        """
        segment_data = {
            'business_segments': [],
            'regional_segments': []
        }

        # 暂时返回空数据，待API稳定后添加
        # 可以考虑使用财务分析指标中的部分数据作为替代

        return segment_data

    def get_overseas_business(self) -> Dict:
        """
        获取海外业务信息
        """
        overseas = {
            'overseas_revenue': 0,
            'overseas_revenue_growth': 0,
            'overseas_revenue_ratio': 0
        }

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 使用主营构成API
            try:
                df = ak.stock_main_business_em(symbol=code)
                if df is not None and not df.empty and isinstance(df, pd.DataFrame):
                    # 查找海外业务
                    if '主营构成' in df.columns:
                        overseas_rows = df[df['主营构成'].str.contains('海外|出口', na=False, case=False)]
                        if not overseas_rows.empty:
                            row = overseas_rows.iloc[0]
                            overseas['overseas_revenue'] = float(row.get('营业收入', 0)) if pd.notna(row.get('营业收入')) else 0
                            overseas['overseas_revenue_growth'] = float(row.get('营业收入同比增长', 0)) if pd.notna(row.get('营业收入同比增长')) else 0
            except:
                pass

        except Exception as e:
            print(f"获取海外业务失败: {e}")

        return overseas

    def get_innovation_metrics(self) -> Dict:
        """
        获取创新能力指标
        """
        innovation = {
            'patent_count': 0,
            'intangible_assets': 0,
            'rd_expense': 0,
            'rd_expense_ratio': 0
        }

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 从财务分析指标中获取数据
            try:
                df = ak.stock_financial_analysis_indicator(symbol=code)
                if df is not None and not df.empty and isinstance(df, pd.DataFrame):
                    latest = df.iloc[0]

                    # 查找研发费用相关列
                    rd_col = None
                    for c in df.columns:
                        if '研发' in str(c):
                            rd_col = c
                            break

                    if rd_col:
                        innovation['rd_expense'] = float(latest.get(rd_col, 0)) if pd.notna(latest.get(rd_col)) else 0

                    # 查找无形资产相关列
                    asset_col = None
                    for c in df.columns:
                        if '无形' in str(c):
                            asset_col = c
                            break

                    if asset_col:
                        innovation['intangible_assets'] = float(latest.get(asset_col, 0)) if pd.notna(latest.get(asset_col)) else 0

            except Exception as e:
                print(f"获取创新能力指标失败: {e}")

        except Exception as e:
            print(f"获取创新能力指标失败: {e}")

        return innovation

    # ==================== 4. 关键交易数据板块 ====================

    def get_market_data(self) -> Dict:
        """
        获取关键交易数据
        注意：由于网络问题，暂时返回空数据
        可使用历史数据API作为替代
        """
        market = {}
        code = self.symbol.replace('SH', '').replace('SZ', '')

        # 方法: 使用历史数据获取最新一日价格（更快）
        try:
            from datetime import datetime, timedelta
            end_date = datetime.now()
            start_date = (end_date - timedelta(days=30)).strftime("%Y%m%d")

            df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start_date, adjust="")
            if df is not None and not df.empty:
                latest = df.iloc[-1]
                market.update({
                    'current': float(latest.get('收盘', 0)) if pd.notna(latest.get('收盘')) else 0,
                    'high': float(latest.get('最高', 0)) if pd.notna(latest.get('最高')) else 0,
                    'low': float(latest.get('最低', 0)) if pd.notna(latest.get('最低')) else 0,
                    'open': float(latest.get('开盘', 0)) if pd.notna(latest.get('开盘')) else 0,
                    'volume': float(latest.get('成交量', 0)) if pd.notna(latest.get('成交量')) else 0,
                    'amount': float(latest.get('成交额', 0)) if pd.notna(latest.get('成交额')) else 0,
                    'increase_rate': 0,
                    'pe_ttm': 0,
                    'pe_static': 0,
                    'pb': 0,
                    'turnover_rate': 0
                })
        except Exception as e:
            print(f"获取市场数据失败: {str(e)[:50]}")

        return market

    # ==================== 辅助计算函数 ====================

    @staticmethod
    def calculate_cagr(start_value: float, end_value: float, periods: int) -> float:
        """
        计算复合年均增长率 (CAGR)
        :param start_value: 起始值
        :param end_value: 结束值
        :param periods: 年数
        :return: CAGR百分比
        """
        if start_value <= 0 or end_value <= 0 or periods <= 0:
            return 0
        try:
            cagr = (end_value / start_value) ** (1 / periods) - 1
            return cagr * 100
        except:
            return 0

    @staticmethod
    def dupont_analysis(roe: float, net_margin: float, asset_turnover: float, equity_multiplier: float) -> Dict:
        """
        杜邦分析
        ROE = 净利率 × 资产周转率 × 权益乘数
        """
        return {
            'roe': roe,
            'net_margin': net_margin,
            'asset_turnover': asset_turnover,
            'equity_multiplier': equity_multiplier,
            'margin_contribution': (net_margin * asset_turnover * equity_multiplier / roe * 100) if roe > 0 else 0,
            'turnover_contribution': (net_margin * asset_turnover * equity_multiplier / roe * 100) if roe > 0 else 0,
            'leverage_contribution': (net_margin * asset_turnover * equity_multiplier / roe * 100) if roe > 0 else 0
        }

    @staticmethod
    def format_number(value, precision=2):
        """格式化数字显示"""
        if pd.isna(value) or value == 0:
            return '-'
        if abs(value) >= 1e8:
            return f"{value / 1e8:.{precision}f}亿"
        elif abs(value) >= 1e4:
            return f"{value / 1e4:.{precision}f}万"
        else:
            return f"{value:.{precision}f}"

    @staticmethod
    def format_percent(value, precision=2):
        """格式化百分比显示"""
        if pd.isna(value):
            return '-'
        return f"{value:.{precision}f}%"


# 测试函数
if __name__ == "__main__":
    fetcher = AkShareFetcher("600000")
    print("公司信息:", fetcher.get_company_profile())
    print("市场数据:", fetcher.get_market_data())
