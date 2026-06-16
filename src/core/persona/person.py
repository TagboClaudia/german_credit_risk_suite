# src/core/ml_pipeline/person.py
"""
Person/Customer Class for Credit Risk Assessment
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from datetime import datetime


@dataclass
class Person:
    """
    Customer/Person class representing a loan applicant with all relevant features

    Attributes:
    -----------
    customer_id : str
        Unique customer identifier
    age : int
        Customer's age in years
    monthly_income_eur : float
        Monthly income in Euros
    internal_credit_score : int
        Internal credit score (300-850 range)
    credit_worthiness : float
        Normalized credit score (0-1 scale)
    debt_to_income_ratio : float
        Total debt to monthly income ratio (%)
    num_late_payments_last_2y : int
        Number of late payments in last 2 years
    has_existing_loan : int
        Whether customer has existing loan (0 or 1)
    employment_years : int
        Years of employment
    loan_amount_requested_eur : float
        Requested loan amount in Euros
    loan_to_income_ratio : float
        Requested loan amount to monthly income ratio
    combined_risk_score : float
        Composite risk score (0-1, higher = more risk)
    credit_score_squared : int
        Squared credit score for non-linear effects
    income_creditscore_interaction : float
        Interaction term between income and credit score
    """

    # Core identifiers
    customer_id: str

    # Demographic features
    age: int
    monthly_income_eur: float
    employment_years: int

    # Credit features
    internal_credit_score: int
    credit_worthiness: float
    credit_score_squared: int

    # Debt features
    debt_to_income_ratio: float
    num_late_payments_last_2y: int
    has_existing_loan: int

    # Loan features
    loan_amount_requested_eur: float
    loan_to_income_ratio: float

    # Risk scores
    combined_risk_score: float
    income_creditscore_interaction: float

    # Optional additional fields
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    gender: Optional[str] = None
    marital_status: Optional[str] = None
    dependents: Optional[int] = None
    job_type: Optional[str] = None
    housing_type: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Person':
        """Create Person instance from dictionary"""
        return cls(
            customer_id=data.get('Customer_ID', data.get('customer_id', 'UNKNOWN')),
            age=data.get('Age', data.get('age', 0)),
            monthly_income_eur=data.get('Monthly_Income_EUR', data.get('monthly_income_eur', 0)),
            employment_years=data.get('Employment_Years', data.get('employment_years', 0)),
            internal_credit_score=data.get('Internal_Credit_Score', data.get('internal_credit_score', 300)),
            credit_worthiness=data.get('Credit_Worthiness', data.get('credit_worthiness', 0.5)),
            credit_score_squared=data.get('Credit_Score_Squared', data.get('credit_score_squared', 90000)),
            debt_to_income_ratio=data.get('Debt_to_Income_Ratio', data.get('debt_to_income_ratio', 0)),
            num_late_payments_last_2y=data.get('Num_Late_Payments_Last_2Y', data.get('num_late_payments_last_2y', 0)),
            has_existing_loan=data.get('Has_Existing_Loan', data.get('has_existing_loan', 0)),
            loan_amount_requested_eur=data.get('Loan_Amount_Requested_EUR', data.get('loan_amount_requested_eur', 0)),
            loan_to_income_ratio=data.get('Loan_to_Income_Ratio', data.get('loan_to_income_ratio', 0)),
            combined_risk_score=data.get('Combined_Risk_Score', data.get('combined_risk_score', 0.5)),
            income_creditscore_interaction=data.get('Income_CreditScore_Interaction',
                                                     data.get('income_creditscore_interaction', 0))
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert Person instance to dictionary for model prediction"""
        return {
            'Age': self.age,
            'Monthly_Income_EUR': self.monthly_income_eur,
            'Employment_Years': self.employment_years,
            'Internal_Credit_Score': self.internal_credit_score,
            'Credit_Worthiness': self.credit_worthiness,
            'Credit_Score_Squared': self.credit_score_squared,
            'Debt_to_Income_Ratio': self.debt_to_income_ratio,
            'Num_Late_Payments_Last_2Y': self.num_late_payments_last_2y,
            'Has_Existing_Loan': self.has_existing_loan,
            'Loan_Amount_Requested_EUR': self.loan_amount_requested_eur,
            'Loan_to_Income_Ratio': self.loan_to_income_ratio,
            'Combined_Risk_Score': self.combined_risk_score,
            'Income_CreditScore_Interaction': self.income_creditscore_interaction
        }

    def get_credit_profile_summary(self) -> Dict[str, Any]:
        """Get a summary of the customer's credit profile"""
        return {
            'customer_id': self.customer_id,
            'credit_score': self.internal_credit_score,
            'credit_rating': self._get_credit_rating(),
            'dti_level': self._get_dti_level(),
            'risk_category': self._get_risk_category(),
            'late_payments_severity': self._get_late_payment_severity(),
            'employment_stability': self._get_employment_stability(),
            'loan_burden': self._get_loan_burden()
        }

    def _get_credit_rating(self) -> str:
        """Get credit rating based on credit score"""
        if self.internal_credit_score >= 740:
            return "Excellent"
        elif self.internal_credit_score >= 670:
            return "Good"
        elif self.internal_credit_score >= 580:
            return "Fair"
        else:
            return "Poor"

    def _get_dti_level(self) -> str:
        """Get DTI level classification"""
        if self.debt_to_income_ratio < 20:
            return "Excellent"
        elif self.debt_to_income_ratio < 36:
            return "Good"
        elif self.debt_to_income_ratio < 50:
            return "Elevated"
        else:
            return "Critical"

    def _get_risk_category(self) -> str:
        """Get overall risk category"""
        if self.combined_risk_score < 0.3:
            return "Low Risk"
        elif self.combined_risk_score < 0.5:
            return "Medium-Low Risk"
        elif self.combined_risk_score < 0.7:
            return "Medium-High Risk"
        else:
            return "High Risk"

    def _get_late_payment_severity(self) -> str:
        """Get late payment severity"""
        if self.num_late_payments_last_2y == 0:
            return "Excellent (No late payments)"
        elif self.num_late_payments_last_2y <= 2:
            return "Minor (1-2 late payments)"
        elif self.num_late_payments_last_2y <= 4:
            return "Moderate (3-4 late payments)"
        else:
            return "Severe (5+ late payments)"

    def _get_employment_stability(self) -> str:
        """Get employment stability assessment"""
        if self.employment_years >= 10:
            return "Very Stable"
        elif self.employment_years >= 5:
            return "Stable"
        elif self.employment_years >= 2:
            return "Moderately Stable"
        else:
            return "Unstable"

    def _get_loan_burden(self) -> str:
        """Get loan burden assessment"""
        if self.loan_to_income_ratio <= 3:
            return "Low Burden"
        elif self.loan_to_income_ratio <= 5:
            return "Moderate Burden"
        elif self.loan_to_income_ratio <= 7:
            return "High Burden"
        else:
            return "Very High Burden"

    def __repr__(self) -> str:
        return f"Person(customer_id={self.customer_id}, credit_score={self.internal_credit_score}, income={self.monthly_income_eur})"


# Predefined example customers
EXAMPLE_CUSTOMERS = {
    'CUST_001': Person(
        customer_id='CUST_001',
        age=35,
        monthly_income_eur=5000,
        internal_credit_score=720,
        credit_worthiness=0.76,
        credit_score_squared=518400,
        debt_to_income_ratio=25,
        num_late_payments_last_2y=0,
        has_existing_loan=0,
        employment_years=8,
        loan_amount_requested_eur=25000,
        loan_to_income_ratio=5.0,
        combined_risk_score=0.25,
        income_creditscore_interaction=36.0
    ),
    'CUST_002': Person(
        customer_id='CUST_002',
        age=28,
        monthly_income_eur=2500,
        internal_credit_score=580,
        credit_worthiness=0.51,
        credit_score_squared=336400,
        debt_to_income_ratio=45,
        num_late_payments_last_2y=3,
        has_existing_loan=1,
        employment_years=3,
        loan_amount_requested_eur=15000,
        loan_to_income_ratio=6.0,
        combined_risk_score=0.55,
        income_creditscore_interaction=14.5
    ),
    'CUST_003': Person(
        customer_id='CUST_003',
        age=52,
        monthly_income_eur=8000,
        internal_credit_score=810,
        credit_worthiness=0.93,
        credit_score_squared=656100,
        debt_to_income_ratio=15,
        num_late_payments_last_2y=0,
        has_existing_loan=0,
        employment_years=20,
        loan_amount_requested_eur=50000,
        loan_to_income_ratio=6.25,
        combined_risk_score=0.15,
        income_creditscore_interaction=64.8
    ),
    'CUST_004': Person(
        customer_id='CUST_004',
        age=45,
        monthly_income_eur=3500,
        internal_credit_score=650,
        credit_worthiness=0.64,
        credit_score_squared=422500,
        debt_to_income_ratio=35,
        num_late_payments_last_2y=1,
        has_existing_loan=1,
        employment_years=12,
        loan_amount_requested_eur=30000,
        loan_to_income_ratio=8.57,
        combined_risk_score=0.42,
        income_creditscore_interaction=22.75
    )
}


def get_example_customer(customer_id: str = 'CUST_001') -> Person:
    """Get an example customer by ID"""
    return EXAMPLE_CUSTOMERS.get(customer_id, EXAMPLE_CUSTOMERS['CUST_001'])


def get_all_example_customers() -> list:
    """Get all example customers"""
    return list(EXAMPLE_CUSTOMERS.values())