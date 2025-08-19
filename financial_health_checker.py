import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class BalanceSheet:
    date: date
    cash_and_equivalents: float
    accounts_receivable: float
    inventory: float
    prepaid_expenses: float
    other_current_assets: float
    property_plant_equipment: float
    accumulated_depreciation: float
    intangible_assets: float
    other_long_term_assets: float
    accounts_payable: float
    short_term_debt: float
    accrued_expenses: float
    other_current_liabilities: float
    long_term_debt: float
    other_long_term_liabilities: float
    owner_equity: float
    retained_earnings: float

    @property
    def total_current_assets(self) -> float:
        return (self.cash_and_equivalents + self.accounts_receivable + 
                self.inventory + self.prepaid_expenses + self.other_current_assets)
    
    @property
    def total_assets(self) -> float:
        return (self.total_current_assets + self.property_plant_equipment - 
                self.accumulated_depreciation + self.intangible_assets + 
                self.other_long_term_assets)
    
    @property
    def total_current_liabilities(self) -> float:
        return (self.accounts_payable + self.short_term_debt + 
                self.accrued_expenses + self.other_current_liabilities)
    
    @property
    def total_liabilities(self) -> float:
        return (self.total_current_liabilities + self.long_term_debt + 
                self.other_long_term_liabilities)
    
    @property
    def total_equity(self) -> float:
        return self.owner_equity + self.retained_earnings

@dataclass
class IncomeStatement:
    date: date
    revenue: float
    cost_of_goods_sold: float
    gross_profit: float
    operating_expenses: float
    depreciation_expense: float
    interest_expense: float
    other_income: float
    tax_expense: float
    net_income: float

    @property
    def ebitda(self) -> float:
        return self.net_income + self.tax_expense + self.interest_expense + self.depreciation_expense
    
    @property
    def operating_income(self) -> float:
        return self.gross_profit - self.operating_expenses - self.depreciation_expense

@dataclass
class CashFlowStatement:
    date: date
    net_income: float
    depreciation: float
    changes_in_working_capital: float
    other_operating_activities: float
    capital_expenditures: float
    other_investing_activities: float
    debt_issuance: float
    debt_payments: float
    owner_contributions: float
    owner_withdrawals: float
    other_financing_activities: float

    @property
    def operating_cash_flow(self) -> float:
        return (self.net_income + self.depreciation + 
                self.changes_in_working_capital + self.other_operating_activities)
    
    @property
    def investing_cash_flow(self) -> float:
        return self.capital_expenditures + self.other_investing_activities
    
    @property
    def financing_cash_flow(self) -> float:
        return (self.debt_issuance - self.debt_payments + 
                self.owner_contributions - self.owner_withdrawals + 
                self.other_financing_activities)
    
    @property
    def net_cash_flow(self) -> float:
        return self.operating_cash_flow + self.investing_cash_flow + self.financing_cash_flow

@dataclass
class FinancialRatios:
    current_ratio: float
    quick_ratio: float
    cash_ratio: float
    debt_to_equity: float
    debt_to_assets: float
    interest_coverage: float
    gross_margin: float
    operating_margin: float
    net_margin: float
    roa: float
    roe: float
    asset_turnover: float
    inventory_turnover: float
    receivables_turnover: float
    days_sales_outstanding: float
    days_inventory_outstanding: float
    working_capital: float
    working_capital_ratio: float

@dataclass
class FinancialHealthScore:
    liquidity_score: float
    profitability_score: float
    leverage_score: float
    efficiency_score: float
    overall_score: float
    grade: str
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]

class FinancialHealthChecker:
    def __init__(self):
        self.balance_sheets: List[BalanceSheet] = []
        self.income_statements: List[IncomeStatement] = []
        self.cash_flow_statements: List[CashFlowStatement] = []
        self.company_name: str = ""
        self.industry: str = ""
    
    def add_financial_statements(self, balance_sheet: BalanceSheet, 
                               income_statement: IncomeStatement,
                               cash_flow_statement: CashFlowStatement):
        self.balance_sheets.append(balance_sheet)
        self.income_statements.append(income_statement)
        self.cash_flow_statements.append(cash_flow_statement)
    
    def calculate_ratios(self, balance_sheet: BalanceSheet, 
                        income_statement: IncomeStatement) -> FinancialRatios:
        
        current_ratio = (balance_sheet.total_current_assets / 
                        balance_sheet.total_current_liabilities 
                        if balance_sheet.total_current_liabilities > 0 else 0)
        
        liquid_assets = balance_sheet.cash_and_equivalents + balance_sheet.accounts_receivable
        quick_ratio = (liquid_assets / balance_sheet.total_current_liabilities 
                      if balance_sheet.total_current_liabilities > 0 else 0)
        
        cash_ratio = (balance_sheet.cash_and_equivalents / 
                     balance_sheet.total_current_liabilities 
                     if balance_sheet.total_current_liabilities > 0 else 0)
        
        debt_to_equity = (balance_sheet.total_liabilities / balance_sheet.total_equity 
                         if balance_sheet.total_equity > 0 else float('inf'))
        
        debt_to_assets = (balance_sheet.total_liabilities / balance_sheet.total_assets 
                         if balance_sheet.total_assets > 0 else 0)
        
        interest_coverage = (income_statement.ebitda / income_statement.interest_expense 
                           if income_statement.interest_expense > 0 else float('inf'))
        
        gross_margin = (income_statement.gross_profit / income_statement.revenue * 100 
                       if income_statement.revenue > 0 else 0)
        
        operating_margin = (income_statement.operating_income / income_statement.revenue * 100 
                           if income_statement.revenue > 0 else 0)
        
        net_margin = (income_statement.net_income / income_statement.revenue * 100 
                     if income_statement.revenue > 0 else 0)
        
        roa = (income_statement.net_income / balance_sheet.total_assets * 100 
               if balance_sheet.total_assets > 0 else 0)
        
        roe = (income_statement.net_income / balance_sheet.total_equity * 100 
               if balance_sheet.total_equity > 0 else 0)
        
        asset_turnover = (income_statement.revenue / balance_sheet.total_assets 
                         if balance_sheet.total_assets > 0 else 0)
        
        inventory_turnover = (income_statement.cost_of_goods_sold / balance_sheet.inventory 
                             if balance_sheet.inventory > 0 else 0)
        
        receivables_turnover = (income_statement.revenue / balance_sheet.accounts_receivable 
                               if balance_sheet.accounts_receivable > 0 else 0)
        
        days_sales_outstanding = (365 / receivables_turnover if receivables_turnover > 0 else 0)
        days_inventory_outstanding = (365 / inventory_turnover if inventory_turnover > 0 else 0)
        
        working_capital = balance_sheet.total_current_assets - balance_sheet.total_current_liabilities
        working_capital_ratio = (working_capital / balance_sheet.total_assets * 100 
                               if balance_sheet.total_assets > 0 else 0)
        
        return FinancialRatios(
            current_ratio=current_ratio,
            quick_ratio=quick_ratio,
            cash_ratio=cash_ratio,
            debt_to_equity=debt_to_equity,
            debt_to_assets=debt_to_assets,
            interest_coverage=interest_coverage,
            gross_margin=gross_margin,
            operating_margin=operating_margin,
            net_margin=net_margin,
            roa=roa,
            roe=roe,
            asset_turnover=asset_turnover,
            inventory_turnover=inventory_turnover,
            receivables_turnover=receivables_turnover,
            days_sales_outstanding=days_sales_outstanding,
            days_inventory_outstanding=days_inventory_outstanding,
            working_capital=working_capital,
            working_capital_ratio=working_capital_ratio
        )
    
    def score_liquidity(self, ratios: FinancialRatios) -> float:
        score = 0
        
        if ratios.current_ratio >= 2.0:
            score += 30
        elif ratios.current_ratio >= 1.5:
            score += 25
        elif ratios.current_ratio >= 1.2:
            score += 20
        elif ratios.current_ratio >= 1.0:
            score += 15
        else:
            score += 5
        
        if ratios.quick_ratio >= 1.0:
            score += 25
        elif ratios.quick_ratio >= 0.8:
            score += 20
        elif ratios.quick_ratio >= 0.6:
            score += 15
        else:
            score += 5
        
        if ratios.cash_ratio >= 0.2:
            score += 20
        elif ratios.cash_ratio >= 0.1:
            score += 15
        elif ratios.cash_ratio >= 0.05:
            score += 10
        else:
            score += 5
        
        if ratios.working_capital > 0:
            score += 25
        else:
            score += 0
        
        return min(score, 100)
    
    def score_profitability(self, ratios: FinancialRatios) -> float:
        score = 0
        
        if ratios.gross_margin >= 40:
            score += 25
        elif ratios.gross_margin >= 30:
            score += 20
        elif ratios.gross_margin >= 20:
            score += 15
        elif ratios.gross_margin >= 10:
            score += 10
        else:
            score += 5
        
        if ratios.operating_margin >= 15:
            score += 25
        elif ratios.operating_margin >= 10:
            score += 20
        elif ratios.operating_margin >= 5:
            score += 15
        elif ratios.operating_margin >= 0:
            score += 10
        else:
            score += 0
        
        if ratios.net_margin >= 10:
            score += 25
        elif ratios.net_margin >= 5:
            score += 20
        elif ratios.net_margin >= 2:
            score += 15
        elif ratios.net_margin >= 0:
            score += 10
        else:
            score += 0
        
        if ratios.roa >= 15:
            score += 25
        elif ratios.roa >= 10:
            score += 20
        elif ratios.roa >= 5:
            score += 15
        elif ratios.roa >= 0:
            score += 10
        else:
            score += 0
        
        return min(score, 100)
    
    def score_leverage(self, ratios: FinancialRatios) -> float:
        score = 100
        
        if ratios.debt_to_equity > 3.0:
            score -= 40
        elif ratios.debt_to_equity > 2.0:
            score -= 30
        elif ratios.debt_to_equity > 1.0:
            score -= 20
        elif ratios.debt_to_equity > 0.5:
            score -= 10
        
        if ratios.debt_to_assets > 0.6:
            score -= 30
        elif ratios.debt_to_assets > 0.4:
            score -= 20
        elif ratios.debt_to_assets > 0.3:
            score -= 10
        
        if ratios.interest_coverage < 2.0 and ratios.interest_coverage != float('inf'):
            score -= 30
        elif ratios.interest_coverage < 5.0 and ratios.interest_coverage != float('inf'):
            score -= 10
        
        return max(score, 0)
    
    def score_efficiency(self, ratios: FinancialRatios) -> float:
        score = 0
        
        if ratios.asset_turnover >= 2.0:
            score += 25
        elif ratios.asset_turnover >= 1.5:
            score += 20
        elif ratios.asset_turnover >= 1.0:
            score += 15
        elif ratios.asset_turnover >= 0.5:
            score += 10
        else:
            score += 5
        
        if ratios.inventory_turnover >= 12:
            score += 25
        elif ratios.inventory_turnover >= 8:
            score += 20
        elif ratios.inventory_turnover >= 4:
            score += 15
        elif ratios.inventory_turnover >= 2:
            score += 10
        else:
            score += 5
        
        if ratios.days_sales_outstanding <= 30:
            score += 25
        elif ratios.days_sales_outstanding <= 45:
            score += 20
        elif ratios.days_sales_outstanding <= 60:
            score += 15
        elif ratios.days_sales_outstanding <= 90:
            score += 10
        else:
            score += 5
        
        if ratios.receivables_turnover >= 12:
            score += 25
        elif ratios.receivables_turnover >= 8:
            score += 20
        elif ratios.receivables_turnover >= 6:
            score += 15
        elif ratios.receivables_turnover >= 4:
            score += 10
        else:
            score += 5
        
        return min(score, 100)
    
    def calculate_health_score(self, ratios: FinancialRatios) -> FinancialHealthScore:
        liquidity_score = self.score_liquidity(ratios)
        profitability_score = self.score_profitability(ratios)
        leverage_score = self.score_leverage(ratios)
        efficiency_score = self.score_efficiency(ratios)
        
        overall_score = (liquidity_score * 0.25 + profitability_score * 0.35 + 
                        leverage_score * 0.25 + efficiency_score * 0.15)
        
        if overall_score >= 90:
            grade = "A+"
        elif overall_score >= 85:
            grade = "A"
        elif overall_score >= 80:
            grade = "A-"
        elif overall_score >= 75:
            grade = "B+"
        elif overall_score >= 70:
            grade = "B"
        elif overall_score >= 65:
            grade = "B-"
        elif overall_score >= 60:
            grade = "C+"
        elif overall_score >= 55:
            grade = "C"
        elif overall_score >= 50:
            grade = "C-"
        elif overall_score >= 40:
            grade = "D"
        else:
            grade = "F"
        
        strengths = []
        weaknesses = []
        recommendations = []
        
        if liquidity_score >= 80:
            strengths.append("Strong liquidity position")
        elif liquidity_score < 60:
            weaknesses.append("Poor liquidity management")
            recommendations.append("Improve cash flow management and reduce current liabilities")
        
        if profitability_score >= 80:
            strengths.append("Excellent profitability")
        elif profitability_score < 60:
            weaknesses.append("Low profitability")
            recommendations.append("Focus on cost reduction and revenue optimization")
        
        if leverage_score >= 80:
            strengths.append("Conservative debt management")
        elif leverage_score < 60:
            weaknesses.append("High debt burden")
            recommendations.append("Reduce debt levels and improve debt service coverage")
        
        if efficiency_score >= 80:
            strengths.append("Efficient asset utilization")
        elif efficiency_score < 60:
            weaknesses.append("Inefficient asset management")
            recommendations.append("Improve inventory management and accelerate collections")
        
        if ratios.current_ratio < 1.0:
            recommendations.append("Increase current assets or reduce short-term liabilities")
        
        if ratios.days_sales_outstanding > 60:
            recommendations.append("Implement stricter credit policies and collection procedures")
        
        if ratios.inventory_turnover < 4:
            recommendations.append("Optimize inventory levels and improve demand forecasting")
        
        return FinancialHealthScore(
            liquidity_score=liquidity_score,
            profitability_score=profitability_score,
            leverage_score=leverage_score,
            efficiency_score=efficiency_score,
            overall_score=overall_score,
            grade=grade,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations
        )
    
    def analyze_trends(self) -> Dict:
        if len(self.balance_sheets) < 2:
            return {}
        
        trends = {}
        
        latest_bs = self.balance_sheets[-1]
        previous_bs = self.balance_sheets[-2]
        latest_is = self.income_statements[-1]
        previous_is = self.income_statements[-2]
        
        revenue_growth = ((latest_is.revenue - previous_is.revenue) / previous_is.revenue * 100 
                         if previous_is.revenue > 0 else 0)
        
        profit_growth = ((latest_is.net_income - previous_is.net_income) / abs(previous_is.net_income) * 100 
                        if previous_is.net_income != 0 else 0)
        
        asset_growth = ((latest_bs.total_assets - previous_bs.total_assets) / previous_bs.total_assets * 100 
                       if previous_bs.total_assets > 0 else 0)
        
        debt_growth = ((latest_bs.total_liabilities - previous_bs.total_liabilities) / previous_bs.total_liabilities * 100 
                      if previous_bs.total_liabilities > 0 else 0)
        
        trends = {
            'revenue_growth': revenue_growth,
            'profit_growth': profit_growth,
            'asset_growth': asset_growth,
            'debt_growth': debt_growth,
            'improving_trends': [],
            'concerning_trends': []
        }
        
        if revenue_growth > 5:
            trends['improving_trends'].append(f"Revenue growing at {revenue_growth:.1f}%")
        elif revenue_growth < -5:
            trends['concerning_trends'].append(f"Revenue declining at {abs(revenue_growth):.1f}%")
        
        if profit_growth > 10:
            trends['improving_trends'].append(f"Profit growing at {profit_growth:.1f}%")
        elif profit_growth < -10:
            trends['concerning_trends'].append(f"Profit declining at {abs(profit_growth):.1f}%")
        
        if debt_growth > 20:
            trends['concerning_trends'].append(f"Debt increasing rapidly at {debt_growth:.1f}%")
        
        return trends
    
    def get_comprehensive_analysis(self) -> Dict:
        if not self.balance_sheets or not self.income_statements:
            return {}
        
        latest_bs = self.balance_sheets[-1]
        latest_is = self.income_statements[-1]
        latest_cf = self.cash_flow_statements[-1] if self.cash_flow_statements else None
        
        ratios = self.calculate_ratios(latest_bs, latest_is)
        health_score = self.calculate_health_score(ratios)
        trends = self.analyze_trends()
        
        return {
            'company_info': {
                'name': self.company_name,
                'industry': self.industry,
                'analysis_date': latest_bs.date.strftime('%Y-%m-%d')
            },
            'financial_ratios': ratios,
            'health_score': health_score,
            'trends': trends,
            'cash_flow_analysis': {
                'operating_cash_flow': latest_cf.operating_cash_flow if latest_cf else 0,
                'investing_cash_flow': latest_cf.investing_cash_flow if latest_cf else 0,
                'financing_cash_flow': latest_cf.financing_cash_flow if latest_cf else 0,
                'net_cash_flow': latest_cf.net_cash_flow if latest_cf else 0
            } if latest_cf else {}
        }

def create_sample_data() -> FinancialHealthChecker:
    checker = FinancialHealthChecker()
    checker.company_name = "TechStart Solutions LLC"
    checker.industry = "Technology Services"
    
    # Sample data for 3 years to show trends
    sample_data = [
        # Year 1 (2022)
        {
            'balance_sheet': BalanceSheet(
                date=date(2022, 12, 31),
                cash_and_equivalents=45000,
                accounts_receivable=32000,
                inventory=15000,
                prepaid_expenses=3000,
                other_current_assets=2000,
                property_plant_equipment=85000,
                accumulated_depreciation=15000,
                intangible_assets=25000,
                other_long_term_assets=5000,
                accounts_payable=18000,
                short_term_debt=12000,
                accrued_expenses=8000,
                other_current_liabilities=4000,
                long_term_debt=45000,
                other_long_term_liabilities=3000,
                owner_equity=75000,
                retained_earnings=32000
            ),
            'income_statement': IncomeStatement(
                date=date(2022, 12, 31),
                revenue=180000,
                cost_of_goods_sold=72000,
                gross_profit=108000,
                operating_expenses=65000,
                depreciation_expense=8000,
                interest_expense=4500,
                other_income=1000,
                tax_expense=6500,
                net_income=25000
            ),
            'cash_flow': CashFlowStatement(
                date=date(2022, 12, 31),
                net_income=25000,
                depreciation=8000,
                changes_in_working_capital=-5000,
                other_operating_activities=2000,
                capital_expenditures=-15000,
                other_investing_activities=0,
                debt_issuance=20000,
                debt_payments=8000,
                owner_contributions=10000,
                owner_withdrawals=12000,
                other_financing_activities=0
            )
        },
        # Year 2 (2023)
        {
            'balance_sheet': BalanceSheet(
                date=date(2023, 12, 31),
                cash_and_equivalents=52000,
                accounts_receivable=38000,
                inventory=18000,
                prepaid_expenses=3500,
                other_current_assets=2500,
                property_plant_equipment=95000,
                accumulated_depreciation=22000,
                intangible_assets=30000,
                other_long_term_assets=6000,
                accounts_payable=22000,
                short_term_debt=15000,
                accrued_expenses=9000,
                other_current_liabilities=5000,
                long_term_debt=42000,
                other_long_term_liabilities=4000,
                owner_equity=85000,
                retained_earnings=42000
            ),
            'income_statement': IncomeStatement(
                date=date(2023, 12, 31),
                revenue=220000,
                cost_of_goods_sold=88000,
                gross_profit=132000,
                operating_expenses=78000,
                depreciation_expense=9000,
                interest_expense=4200,
                other_income=1500,
                tax_expense=8500,
                net_income=33800
            ),
            'cash_flow': CashFlowStatement(
                date=date(2023, 12, 31),
                net_income=33800,
                depreciation=9000,
                changes_in_working_capital=-8000,
                other_operating_activities=2500,
                capital_expenditures=-18000,
                other_investing_activities=-2000,
                debt_issuance=0,
                debt_payments=5000,
                owner_contributions=5000,
                owner_withdrawals=15000,
                other_financing_activities=0
            )
        },
        # Year 3 (2024)
        {
            'balance_sheet': BalanceSheet(
                date=date(2024, 12, 31),
                cash_and_equivalents=48000,
                accounts_receivable=45000,
                inventory=22000,
                prepaid_expenses=4000,
                other_current_assets=3000,
                property_plant_equipment=110000,
                accumulated_depreciation=30000,
                intangible_assets=35000,
                other_long_term_assets=8000,
                accounts_payable=28000,
                short_term_debt=18000,
                accrued_expenses=11000,
                other_current_liabilities=6000,
                long_term_debt=48000,
                other_long_term_liabilities=5000,
                owner_equity=95000,
                retained_earnings=52000
            ),
            'income_statement': IncomeStatement(
                date=date(2024, 12, 31),
                revenue=275000,
                cost_of_goods_sold=110000,
                gross_profit=165000,
                operating_expenses=98000,
                depreciation_expense=10000,
                interest_expense=4800,
                other_income=2000,
                tax_expense=11500,
                net_income=42700
            ),
            'cash_flow': CashFlowStatement(
                date=date(2024, 12, 31),
                net_income=42700,
                depreciation=10000,
                changes_in_working_capital=-12000,
                other_operating_activities=3000,
                capital_expenditures=-25000,
                other_investing_activities=-3000,
                debt_issuance=8000,
                debt_payments=3000,
                owner_contributions=0,
                owner_withdrawals=18000,
                other_financing_activities=0
            )
        }
    ]
    
    for year_data in sample_data:
        checker.add_financial_statements(
            year_data['balance_sheet'],
            year_data['income_statement'],
            year_data['cash_flow']
        )
    
    return checker

def create_visualizations(checker: FinancialHealthChecker):
    analysis = checker.get_comprehensive_analysis()
    
    if not analysis:
        print("No data available for visualization")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Financial Health Score Breakdown
    scores = [
        analysis['health_score'].liquidity_score,
        analysis['health_score'].profitability_score,
        analysis['health_score'].leverage_score,
        analysis['health_score'].efficiency_score
    ]
    categories = ['Liquidity', 'Profitability', 'Leverage', 'Efficiency']
    colors = ['blue', 'green', 'orange', 'purple']
    
    bars = axes[0, 0].bar(categories, scores, color=colors, alpha=0.7)
    axes[0, 0].set_title('Financial Health Score Breakdown')
    axes[0, 0].set_ylabel('Score (0-100)')
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Target: 70+')
    
    for bar, score in zip(bars, scores):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                       f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
    
    axes[0, 0].legend()
    
    # Revenue and Profit Trends
    if len(checker.income_statements) >= 2:
        years = [stmt.date.year for stmt in checker.income_statements]
        revenues = [stmt.revenue / 1000 for stmt in checker.income_statements]
        profits = [stmt.net_income / 1000 for stmt in checker.income_statements]
        
        axes[0, 1].plot(years, revenues, marker='o', linewidth=2, label='Revenue', color='blue')
        axes[0, 1].plot(years, profits, marker='s', linewidth=2, label='Net Income', color='green')
        axes[0, 1].set_title('Revenue and Profit Trends')
        axes[0, 1].set_ylabel('Amount ($000s)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Key Financial Ratios
    ratios = analysis['financial_ratios']
    ratio_names = ['Current\nRatio', 'Quick\nRatio', 'Debt/Equity', 'ROA (%)', 'Asset\nTurnover']
    ratio_values = [
        ratios.current_ratio,
        ratios.quick_ratio,
        min(ratios.debt_to_equity, 5),  # Cap at 5 for visualization
        ratios.roa,
        ratios.asset_turnover
    ]
    
    bars = axes[1, 0].bar(ratio_names, ratio_values, color='skyblue', alpha=0.7)
    axes[1, 0].set_title('Key Financial Ratios')
    axes[1, 0].set_ylabel('Ratio Value')
    
    for bar, value in zip(bars, ratio_values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(ratio_values)*0.01, 
                       f'{value:.2f}', ha='center', va='bottom', fontsize=9)
    
    # Cash Flow Analysis
    if analysis.get('cash_flow_analysis'):
        cf = analysis['cash_flow_analysis']
        cf_categories = ['Operating', 'Investing', 'Financing', 'Net']
        cf_values = [
            cf['operating_cash_flow'] / 1000,
            cf['investing_cash_flow'] / 1000,
            cf['financing_cash_flow'] / 1000,
            cf['net_cash_flow'] / 1000
        ]
        
        colors = ['green' if v >= 0 else 'red' for v in cf_values]
        bars = axes[1, 1].bar(cf_categories, cf_values, color=colors, alpha=0.7)
        axes[1, 1].set_title('Cash Flow Analysis')
        axes[1, 1].set_ylabel('Cash Flow ($000s)')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        for bar, value in zip(bars, cf_values):
            y_offset = max(cf_values)*0.02 if value >= 0 else -abs(min(cf_values))*0.05
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, 
                           bar.get_height() + y_offset, 
                           f'{value:.1f}', ha='center', va='bottom' if value >= 0 else 'top', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('financial_health_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("=== Small Business Financial Health Checker ===\n")
    
    print("Loading sample financial data...")
    checker = create_sample_data()
    
    print(f"Analyzing financial health for: {checker.company_name}")
    print(f"Industry: {checker.industry}")
    print(f"Analysis period: {len(checker.balance_sheets)} years\n")
    
    analysis = checker.get_comprehensive_analysis()
    
    if not analysis:
        print("No financial data available for analysis.")
        return
    
    print("1. Financial Health Summary:")
    health = analysis['health_score']
    print(f"Overall Score: {health.overall_score:.1f}/100 (Grade: {health.grade})")
    print(f"  Liquidity Score: {health.liquidity_score:.1f}/100")
    print(f"  Profitability Score: {health.profitability_score:.1f}/100")
    print(f"  Leverage Score: {health.leverage_score:.1f}/100")
    print(f"  Efficiency Score: {health.efficiency_score:.1f}/100")
    
    print(f"\n2. Key Financial Ratios:")
    ratios = analysis['financial_ratios']
    print(f"Liquidity Ratios:")
    print(f"  Current Ratio: {ratios.current_ratio:.2f}")
    print(f"  Quick Ratio: {ratios.quick_ratio:.2f}")
    print(f"  Cash Ratio: {ratios.cash_ratio:.2f}")
    print(f"  Working Capital: ${ratios.working_capital:,.0f}")
    
    print(f"\nProfitability Ratios:")
    print(f"  Gross Margin: {ratios.gross_margin:.1f}%")
    print(f"  Operating Margin: {ratios.operating_margin:.1f}%")
    print(f"  Net Margin: {ratios.net_margin:.1f}%")
    print(f"  Return on Assets: {ratios.roa:.1f}%")
    print(f"  Return on Equity: {ratios.roe:.1f}%")
    
    print(f"\nLeverage Ratios:")
    print(f"  Debt-to-Equity: {ratios.debt_to_equity:.2f}")
    print(f"  Debt-to-Assets: {ratios.debt_to_assets:.2f}")
    print(f"  Interest Coverage: {ratios.interest_coverage:.1f}x")
    
    print(f"\nEfficiency Ratios:")
    print(f"  Asset Turnover: {ratios.asset_turnover:.2f}x")
    print(f"  Inventory Turnover: {ratios.inventory_turnover:.1f}x")
    print(f"  Days Sales Outstanding: {ratios.days_sales_outstanding:.0f} days")
    print(f"  Days Inventory Outstanding: {ratios.days_inventory_outstanding:.0f} days")
    
    if analysis.get('trends'):
        print(f"\n3. Financial Trends:")
        trends = analysis['trends']
        print(f"  Revenue Growth: {trends['revenue_growth']:.1f}%")
        print(f"  Profit Growth: {trends['profit_growth']:.1f}%")
        print(f"  Asset Growth: {trends['asset_growth']:.1f}%")
        print(f"  Debt Growth: {trends['debt_growth']:.1f}%")
        
        if trends['improving_trends']:
            print(f"\nImproving Trends:")
            for trend in trends['improving_trends']:
                print(f"  + {trend}")
        
        if trends['concerning_trends']:
            print(f"\nConcerning Trends:")
            for trend in trends['concerning_trends']:
                print(f"  ! {trend}")
    
    if analysis.get('cash_flow_analysis'):
        print(f"\n4. Cash Flow Analysis:")
        cf = analysis['cash_flow_analysis']
        print(f"  Operating Cash Flow: ${cf['operating_cash_flow']:,.0f}")
        print(f"  Investing Cash Flow: ${cf['investing_cash_flow']:,.0f}")
        print(f"  Financing Cash Flow: ${cf['financing_cash_flow']:,.0f}")
        print(f"  Net Cash Flow: ${cf['net_cash_flow']:,.0f}")
    
    print(f"\n5. Strengths:")
    for strength in health.strengths:
        print(f"  + {strength}")
    
    print(f"\n6. Areas for Improvement:")
    for weakness in health.weaknesses:
        print(f"  - {weakness}")
    
    print(f"\n7. Recommendations:")
    for recommendation in health.recommendations:
        print(f"  > {recommendation}")
    
    print(f"\n8. Generating visualizations...")
    create_visualizations(checker)
    print("Financial health analysis charts saved as 'financial_health_analysis.png'")
    
    print(f"\nFinancial health analysis completed!")

if __name__ == "__main__":
    main()