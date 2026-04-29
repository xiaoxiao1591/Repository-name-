"""Tests for src/models.py."""
import pytest
from src.models import (
    FinancialMetric,
    classify_metric,
    extract_value_from_text,
)


class TestFinancialMetricParseValue:
    def test_plain_number(self):
        assert FinancialMetric.parse_value("1234.5") == pytest.approx(1234.5)

    def test_millions(self):
        assert FinancialMetric.parse_value("$1,234.5M") == pytest.approx(1234.5)

    def test_billions(self):
        assert FinancialMetric.parse_value("2B") == pytest.approx(2000.0)

    def test_thousands(self):
        assert FinancialMetric.parse_value("500K") == pytest.approx(0.5)

    def test_none_on_empty(self):
        assert FinancialMetric.parse_value("") is None

    def test_none_on_non_numeric(self):
        assert FinancialMetric.parse_value("N/A") is None


class TestClassifyMetric:
    def test_revenue_is_income(self):
        assert classify_metric("Total Revenue") == "income_statement"

    def test_net_income_is_income(self):
        assert classify_metric("Net Income") == "income_statement"

    def test_total_assets_is_balance(self):
        assert classify_metric("Total Assets") == "balance_sheet"

    def test_cash_flow_is_cash(self):
        assert classify_metric("Operating Cash Flow") == "cash_flow"

    def test_unknown_is_other(self):
        assert classify_metric("Some Random Line Item") == "other"


class TestExtractValueFromText:
    def test_millions(self):
        result = extract_value_from_text("Revenue: $2,500M")
        assert result is not None
        value, unit = result
        assert value == pytest.approx(2500.0)
        assert unit == "M"

    def test_billions_converted_to_millions(self):
        result = extract_value_from_text("Total Assets: $1.5B")
        assert result is not None
        value, unit = result
        assert value == pytest.approx(1500.0)
        assert unit == "M"

    def test_no_value_returns_none(self):
        assert extract_value_from_text("No numbers here") is None

    def test_plain_number_no_unit(self):
        result = extract_value_from_text("EPS: 3.45")
        assert result is not None
        value, unit = result
        assert value == pytest.approx(3.45)
        assert unit == ""
