# -*- coding: utf-8 -*-
"""
A股财报数据采集与处理模块
基于 AkShare 获取A股基本面、财务、行情数据
"""

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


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
            'ultimate_controller': ''
        }

        try:
            # 尝试从东方财富获取
            code = self.symbol.replace('SH', '').replace('SZ', '')
            df = ak.stock_individual_info_em(symbol=code)
            if df is not None and not df.empty:
                info_dict = df.set_index('item')['value'].to_dict()

                profile_data.update({
                    'company_name': info_dict.get('公司名称', ''),
                    'english_name': info_dict.get('英文名称', ''),
                    'former_name': info_dict.get('曾用名', ''),
                    'main_business': info_dict.get('主营业务', ''),
                    'controlling_shareholder': info_dict.get('控股股东', ''),
                    'actual_controller': info_dict.get('实际控制人', ''),
                    'ultimate_controller': info_dict.get('最终控制人', '')
                })

                self.company_name = profile_data['company_name']

        except Exception as e:
            print(f"获取公司基本信息失败: {e}")

        try:
            # 尝试从巨潮资讯获取更详细信息
            code = self.symbol.replace('SH', '').replace('SZ', '')
            df = ak.stock_profile_cninfo(symbol=code)
            if df is not None and not df.empty:
                info = df.iloc[0] if len(df) > 0 else {}
                if 'main_business' in info and pd.notna(info['main_business']):
                    profile_data['main_business'] = str(info['main_business'])
                if 'products' in info and pd.notna(info['products']):
                    profile_data['products'] = str(info['products'])

        except Exception as e:
            print(f"从巨潮资讯获取补充信息失败: {e}")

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
        获取关键财务比率
        包含: 销售净利率、销售毛利率、ROE(加权)、ROE(摊薄)
        """
        ratios_list = []

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 获取主要财务指标
            df = ak.stock_financial_analysis_indicator(symbol=code)
            if df is not None and not df.empty:
                # 提取关键指标
                key_columns = {
                    '报告期': 'report_date',
                    '销售净利率': 'net_profit_margin',
                    '销售毛利率': 'gross_margin',
                    '净资产收益率': 'roe_weighted',
                    '净资产收益率(摊薄)': 'roe_diluted',
                    '每股收益': 'eps',
                    '每股净资产': 'bps'
                }

                available_cols = [c for c in df.columns if c in key_columns]
                if available_cols:
                    df_filtered = df[['报告期'] + available_cols].copy()
                    df_filtered = df_filtered.head(years)
                    ratios_list.append(df_filtered)

        except Exception as e:
            print(f"获取财务比率失败: {e}")

        if ratios_list:
            result = pd.concat(ratios_list, ignore_index=True)
            result = result.sort_values('报告期', ascending=False)
            return result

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

            if df is not None and not df.empty:
                df = df.head(years)

                for idx, row in df.iterrows():
                    if '报告期' in df.columns:
                        structure['dates'].append(row.get('报告期', ''))
                    structure['revenue'].append(row.get('营业总收入', 0))
                    structure['total_cost'].append(row.get('营业总成本', 0))
                    structure['tax_surcharges'].append(row.get('税金及附加', 0))
                    structure['selling_expense'].append(row.get('销售费用', 0))
                    structure['admin_expense'].append(row.get('管理费用', 0))
                    structure['rd_expense'].append(row.get('研发费用', 0))
                    structure['finance_expense'].append(row.get('财务费用', 0))

        except Exception as e:
            print(f"获取成本结构失败: {e}")

        return structure

    # ==================== 3. 运营业务数据板块 ====================

    def get_segment_business(self) -> Dict:
        """
        获取分部业务与区域数据
        """
        segment_data = {
            'business_segments': [],
            'regional_segments': []
        }

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')
            # 尝试获取分部营收数据
            df = ak.stock_business_segment_em(symbol=code)

            if df is not None and not df.empty:
                # 提取业务分部信息
                if '营业收入' in df.columns:
                    segments = []
                    for idx, row in df.iterrows():
                        segments.append({
                            'segment': row.get('分类', ''),
                            'revenue': row.get('营业收入', 0),
                            'revenue_growth': row.get('营业收入同比增长', 0),
                            'gross_margin': row.get('毛利率', 0)
                        })
                    segment_data['business_segments'] = segments[:10]

        except Exception as e:
            print(f"获取分部业务失败: {e}")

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
            df = ak.stock_business_segment_em(symbol=code)

            if df is not None and not df.empty:
                # 查找海外业务
                overseas_rows = df[df['分类'].str.contains('海外|出口', na=False, case=False)]
                if not overseas_rows.empty:
                    row = overseas_rows.iloc[0]
                    overseas['overseas_revenue'] = row.get('营业收入', 0)
                    overseas['overseas_revenue_growth'] = row.get('营业收入同比增长', 0)
                    overseas['overseas_revenue_ratio'] = row.get('收入占比', 0)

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

            # 获取研发费用
            df_profit = ak.stock_profit_sheet_by_yearly_em(symbol=code)
            if df_profit is not None and not df_profit.empty:
                latest = df_profit.iloc[0]
                rd = latest.get('研发费用', 0)
                revenue = latest.get('营业总收入', 0)
                innovation['rd_expense'] = rd
                innovation['rd_expense_ratio'] = (rd / revenue * 100) if revenue > 0 else 0

            # 获取无形资产
            df_balance = ak.stock_balance_sheet_by_yearly_em(symbol=code)
            if df_balance is not None and not df_balance.empty:
                latest = df_balance.iloc[0]
                innovation['intangible_assets'] = latest.get('无形资产', 0)

        except Exception as e:
            print(f"获取创新能力指标失败: {e}")

        return innovation

    # ==================== 4. 关键交易数据板块 ====================

    def get_market_data(self) -> Dict:
        """
        获取关键交易数据
        """
        market = {}

        try:
            code = self.symbol.replace('SH', '').replace('SZ', '')

            # 获取实时行情
            df = ak.stock_zh_a_spot_em()
            stock_data = df[df['代码'] == code]

            if not stock_data.empty:
                row = stock_data.iloc[0]
                market.update({
                    'high': row.get('最高', 0),
                    'low': row.get('最低', 0),
                    'open': row.get('今开', 0),
                    'pre_close': row.get('昨收', 0),
                    'current': row.get('最新价', 0),
                    'amplitude': row.get('振幅', 0),
                    'limit_up': row.get('涨停', 0),
                    'limit_down': row.get('跌停', 0),
                    'volume': row.get('成交量', 0),
                    'amount': row.get('成交额', 0),
                    'volume_ratio': row.get('量比', 0),
                    'turnover_rate': row.get('换手率', 0),
                    'pe_ttm': row.get('市盈率-动态', 0),
                    'pe_static': row.get('市盈率-静态', 0),
                    'pb': row.get('市净率', 0),
                    'total_cap': row.get('总市值', 0),
                    'circulating_cap': row.get('流通市值', 0),
                    'total_shares': row.get('总股本', 0),
                    'float_shares': row.get('流通股', 0)
                })

        except Exception as e:
            print(f"获取市场数据失败: {e}")

        return {k: v for k, v in market.items() if pd.notna(v)}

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
