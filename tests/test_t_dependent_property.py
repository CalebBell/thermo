'''Chemical Engineering Design Library (ChEDL). Utilities for process modeling.
Copyright (C) 2016, Caleb Bell <Caleb.Andrew.Bell@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''
from math import log

import pytest
from fluids.numerics import assert_close

from thermo.utils import TDependentProperty


def test_local_constant_method():
    # Test user defined method

    # Within valid T range
    obj = TDependentProperty(extrapolation='linear')
    constant = 100.
    T1 = T = 300.
    T2 = 310.
    dT = T2 - T1
    obj.add_method(constant)
    assert_close(obj.T_dependent_property(T), constant)
    for order in (1, 2, 3):
        assert_close(obj.T_dependent_property_derivative(T, order), 0.)
    assert_close(obj.T_dependent_property_integral(T1, T2), constant * dT)
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), constant * log(T2 / T1))

    # Extrapolate
    Tmin = 350.
    Tmax = 400.
    obj.add_method(constant, Tmin, Tmax)
    obj.extrapolation = 'constant'
    assert_close(obj.T_dependent_property(T), constant)
    for order in (1, 2, 3):
        assert_close(obj.T_dependent_property_derivative(T, order), 0., atol=1e-6)
    assert_close(obj.T_dependent_property_integral(T1, T2), constant * dT)
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), constant * log(T2 / T1))

    # Test extrapolation on both sides
    assert_close(obj.T_dependent_property_integral(Tmin - 50, Tmax + 50), constant * (100 + Tmax - Tmin))
    assert_close(obj.T_dependent_property_integral_over_T(Tmin - 50, Tmax + 50), constant * log((Tmax + 50) / (Tmin - 50)))

    # Do not allow extrapolation
    obj.extrapolation = None
    obj.add_method(constant, Tmin, Tmax)
    assert obj.T_dependent_property(T) is None

def test_extrapolation():
    obj = TDependentProperty(extrapolation='constant')
    Tmin = 300
    Tmax = 400
    f = lambda T: T
    f_int = lambda T1, T2: (T2*T2 - T1*T1) / 2.
    f_int_over_T = lambda T1, T2: T2 - T1
    obj.add_method(f=f, Tmin=Tmin, Tmax=Tmax)

    with pytest.raises(ValueError):
        obj.extrapolate(350, obj.method, in_range='error')

    T_low = Tmin - 100
    T_inrange = (Tmin + Tmax) * 0.5
    T_high = Tmax + 100
    assert_close(Tmin, obj.extrapolate(T_low, obj.method, in_range='error'))
    assert_close(Tmax, obj.extrapolate(T_high, obj.method, in_range='error'))
    assert_close(Tmin, obj.extrapolate(T_low, obj.method, in_range='low'))
    assert_close(Tmin, obj.extrapolate(T_inrange, obj.method, in_range='low'))
    assert_close(Tmax, obj.extrapolate(T_high, obj.method, in_range='low'))
    assert_close(Tmin, obj.extrapolate(T_low, obj.method, in_range='high'))
    assert_close(Tmax, obj.extrapolate(T_inrange, obj.method, in_range='high'))
    assert_close(Tmax, obj.extrapolate(T_high, obj.method, in_range='high'))

def test_integrals():
    obj = TDependentProperty(extrapolation='constant')
    Tmin = 300
    Tmax = 400
    f = lambda T: T + 10.
    f_int = lambda T1, T2: (T2*T2 - T1*T1) * 0.5 + 10 * (T2 - T1)
    f_int_over_T = lambda T1, T2: T2 - T1 + 10 * log(T2/T1)
    obj.add_method(f=f, f_int=f_int, f_int_over_T=f_int_over_T, Tmin=Tmin, Tmax=Tmax)

    # Within valid T range
    T1 = 300.
    T2 = 310.
    dT = T2 - T1
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate left
    T1 = Tmin - 50
    T2 = Tmin - 25
    dT = T2 - T1
    constant_low = f(Tmin)
    assert_close(obj.T_dependent_property_integral(T1, T2), constant_low * dT)
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), constant_low * log(T2/T1))

    # Extrapolate right
    T1 = Tmax + 25
    T2 = Tmax + 50
    dT = T2 - T1
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), constant_high * dT)
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), constant_high * log(T2/T1))

    # Extrapolate left to center (piece-wise)
    T1 = Tmin - 50
    T2 = Tmin + 25
    constant_low = f(Tmin)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(Tmin, T2) + constant_low * (Tmin - T1))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(Tmin, T2) + constant_low * log(Tmin/T1))

    # Extrapolate right to center (piece-wise)
    T1 = Tmax - 25
    T2 = Tmax + 50
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, Tmax) + constant_high * (T2 - Tmax))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, Tmax) + constant_high * log(T2/Tmax))

    # Extrapolate across both sides (piece-wise)
    T1 = Tmin - 50
    T2 = Tmax + 50
    constant_low = f(Tmin)
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), constant_low * (Tmin - T1) + f_int(Tmin, Tmax) + constant_high * (T2 - Tmax))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), constant_low * log(Tmin/T1) + f_int_over_T(Tmin, Tmax) + constant_high * log(T2/Tmax))

    ### Test linear extrapolation
    obj.extrapolation = 'linear'

    # Extrapolate left
    T1 = Tmin - 50
    T2 = Tmin - 25
    dT = T2 - T1
    constant_low = f(Tmin)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate right
    T1 = Tmax + 25
    T2 = Tmax + 50
    dT = T2 - T1
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate left to center (piece-wise)
    T1 = Tmin - 50
    T2 = Tmin + 25
    constant_low = f(Tmin)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate right to center (piece-wise)
    T1 = Tmax - 25
    T2 = Tmax + 50
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate across both sides (piece-wise)
    T1 = Tmin - 50
    T2 = Tmax + 50
    constant_low = f(Tmin)
    constant_high = f(Tmax)
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

def test_derivative():
    obj = TDependentProperty(extrapolation='linear')
    Tmin = 300
    Tmax = 400
    f = lambda T: T*T*T
    f_der = lambda T: 3*T*T
    f_der2 = lambda T: 6*T
    f_der3 = lambda T: 6
    obj.add_method(f=f, f_der=f_der, f_der2=f_der2, f_der3=f_der3, Tmin=Tmin, Tmax=Tmax)


    T_in_range = (Tmin + Tmax) * 0.5
    for order, fun in zip([1,2,3], [f_der, f_der2, f_der3]):
        # Within valid T range
        assert_close(obj.T_dependent_property_derivative(T_in_range, order=order), fun(T_in_range))

    # Extrapolate left
    T = Tmin - 50
    obj.RAISE_PROPERTY_CALCULATION_ERROR = True
    assert_close(obj.T_dependent_property_derivative(T, order=1), f_der(Tmin))

    # Extrapolate right
    T = Tmax + 50
    assert_close(obj.T_dependent_property_derivative(T, order=1), f_der(Tmax))


def test_local_method():
    # Test user defined method

    # Within valid T range
    obj = TDependentProperty(extrapolation='linear')
    T = 300.
    Tmin = 200.
    Tmax = 400.
    T1 = 300.
    T2 = 310.
    dT = T2 - T1
    f = lambda T: T*T / 1e6
    f_der = lambda T: T / 1e6
    f_der2 = lambda T: 1. / 1e6
    f_der3 = lambda T: 0. / 1e6
    f_int = lambda T1, T2: (T2*T2*T2 - T1*T1*T1) / 3. / 1e6
    f_int_over_T = lambda T1, T2: (T2*T2 - T1*T1) / 2. / 1e6
    obj.add_method(f, Tmin, Tmax, f_der, f_der2, f_der3, f_int, f_int_over_T)
    assert_close(obj.T_dependent_property(T), f(T))
    assert_close(obj.T_dependent_property_derivative(T, 1), f_der(T))
    assert_close(obj.T_dependent_property_derivative(T, 2), f_der2(T))
    assert_close(obj.T_dependent_property_derivative(T, 3), f_der3(T))
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Extrapolate
    Tmin = 300. + 1e-3
    obj.add_method(f, Tmin, Tmax)
    # obj.RAISE_PROPERTY_CALCULATION_ERROR = True
    # obj.CASRN = 'CASRN'
    assert_close(obj.T_dependent_property(T), f(T))
    for order in (1, 2, 3):
        assert obj.T_dependent_property_derivative(T, order) is not None
    assert_close(obj.T_dependent_property_integral(T1, T2), f_int(T1, T2))
    assert_close(obj.T_dependent_property_integral_over_T(T1, T2), f_int_over_T(T1, T2))

    # Do not allow extrapolation
    obj.extrapolation = None
    obj.add_method(f, Tmin, Tmax)
    assert obj.T_dependent_property(T) is None
    assert obj.T_dependent_property_integral(T1, T2) is None
    assert obj.T_dependent_property_integral_over_T(T1, T2) is None

def test_many_local_methods():
    obj = TDependentProperty(extrapolation='linear')
    M1_value = 2.0
    M2_value = 3.0
    obj.add_method(M1_value, name='M1')
    obj.add_method(M2_value, name='M2')
    obj.method = 'M1'
    assert_close(M1_value, obj.T_dependent_property(300.))
    obj.method = 'M2'
    assert_close(M2_value, obj.T_dependent_property(300.))

def test_t_dependent_property_exceptions():
    BAD_METHOD = 'BAD_METHOD'
    CRAZY_METHOD = 'CRAZY_METHOD'
    class MockVaporPressure(TDependentProperty):
        name = 'Vapor pressure'
        units = 'Pa'
        ranked_methods = [BAD_METHOD, CRAZY_METHOD]

        def __init__(self, extrapolation, CASRN, **kwargs):
            self.CASRN = CASRN
            super().__init__(extrapolation, **kwargs)

        def load_all_methods(self, load_data):
            if load_data:
                self.T_limits = {BAD_METHOD: (300., 500.),
                                 CRAZY_METHOD: (300, 500)}
                self.all_methods = {BAD_METHOD, CRAZY_METHOD}

        def calculate(self, T, method):
            if method == BAD_METHOD:
                raise Exception('BAD CALCULATION')
            elif method == CRAZY_METHOD:
                return -1e6
            else:
                return self._base_calculate(T, method)

    MVP = MockVaporPressure(extrapolation='linear', CASRN='7732-18-5')
    MVP.RAISE_PROPERTY_CALCULATION_ERROR = True
    with pytest.raises(RuntimeError):
        try:
            MVP.T_dependent_property(340.)
        except RuntimeError as error:
            assert str(error) == ("Failed to evaluate vapor pressure method "
                                  "'BAD_METHOD' at T=340.0 K for component with "
                                  "CASRN '7732-18-5'")
            raise error
    with pytest.raises(RuntimeError):
        try:
            MVP.T_dependent_property(520.)
        except RuntimeError as error:
            assert str(error) == ("Failed to extrapolate vapor pressure method "
                                  "'BAD_METHOD' at T=520.0 K for component with "
                                  "CASRN '7732-18-5'")
            raise error
    MVP.extrapolation = None
    with pytest.raises(RuntimeError):
        try:
            MVP.T_dependent_property(520.)
        except RuntimeError as error:
            assert str(error) == ("Vapor pressure method 'BAD_METHOD' is not "
                                  "valid at T=520.0 K for component with CASRN "
                                  "'7732-18-5'")
            raise error
    MVP.method = CRAZY_METHOD
    with pytest.raises(RuntimeError):
        try:
            MVP.T_dependent_property(350.)
        except RuntimeError as error:
            assert str(error) == ("Vapor pressure method 'CRAZY_METHOD' "
                                  "computed an invalid value of -1000000.0 Pa "
                                  "for component with CASRN '7732-18-5'")
            raise error
    MVP.method = None
    with pytest.raises(RuntimeError):
        try:
            MVP.T_dependent_property(340.)
        except RuntimeError as error:
            assert str(error) == ("No vapor pressure method selected for "
                                  "component with CASRN '7732-18-5'")
            raise error


def test_extrapolate_integral_bounds_linear():
    from fluids.numerics import quad

    from thermo import HeatCapacityGas, ThermalConductivityLiquid

    # Issue #200 reproducer: linear extrapolation capped by extrapolation_max
    cp = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.1, 10.0]),
        extrapolation="linear",
        extrapolation_max=55.0,
    )
    assert_close(cp(500.0), 55.0)
    expected_int = 5375.0
    expected_int_over_T = 5.0 + 10.0 * log(450.0 / 400.0) + 55.0 * log(500.0 / 450.0)
    assert_close(cp.T_dependent_property_integral(400.0, 500.0), expected_int, rtol=1e-12)
    assert_close(cp.T_dependent_property_integral_over_T(400.0, 500.0), expected_int_over_T, rtol=1e-12)
    # Reversed limits (both via T_dependent_property_* and direct extrapolate_integral*)
    assert_close(cp.T_dependent_property_integral(500.0, 400.0), -expected_int, rtol=1e-12)
    assert_close(cp.T_dependent_property_integral_over_T(500.0, 400.0), -expected_int_over_T, rtol=1e-12)
    assert_close(cp.extrapolate_integral(500.0, 400.0, cp.method), -expected_int, rtol=1e-12)
    assert_close(cp.extrapolate_integral_over_T(500.0, 400.0, cp.method), -expected_int_over_T, rtol=1e-12)
    # Equal limits
    assert cp.T_dependent_property_integral(450.0, 450.0) == 0.0
    assert cp.T_dependent_property_integral_over_T(450.0, 450.0) == 0.0
    assert cp.extrapolate_integral(450.0, 450.0, cp.method) == 0.0
    assert cp.extrapolate_integral_over_T(450.0, 450.0, cp.method) == 0.0

    # Low-T linear crossing extrapolation_min, including falsy zero bound (extrapolation_min=0.0)
    cp_zero_min = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.2, -50.0]),  # f(300)=10, f(250)=0, f(200)=-10
        extrapolation="linear",
        extrapolation_min=0.0,
    )
    assert_close(cp_zero_min(200.0), 0.0)
    # [200, 250] clipped to 0; [250, 300] linear from 0 to 10 -> area = 250
    assert_close(cp_zero_min.T_dependent_property_integral(200.0, 300.0), 250.0, rtol=1e-12)
    expected_zero_over_T = 0.2 * 50.0 - 50.0 * log(300.0 / 250.0)
    assert_close(cp_zero_min.T_dependent_property_integral_over_T(200.0, 300.0), expected_zero_over_T, rtol=1e-12)

    # Crossing BOTH extrapolation_min and extrapolation_max within one interval (3 segments)
    # f(T) = 0.5*T - 150 -> f(400)=50, f(420)=60, f(460)=80, f(500)=100
    cp_two_cross = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.5, -150.0]),
        extrapolation="linear",
        extrapolation_min=60.0,
        extrapolation_max=80.0,
    )
    expected_3seg = 60.0 * 20.0 + 0.5 * (60.0 + 80.0) * 40.0 + 80.0 * 40.0
    expected_3seg_over_T = (
        60.0 * log(420.0 / 400.0)
        + 0.5 * 40.0 - 150.0 * log(460.0 / 420.0)
        + 80.0 * log(500.0 / 460.0)
    )
    assert_close(cp_two_cross.T_dependent_property_integral(400.0, 500.0), expected_3seg, rtol=1e-12)
    assert_close(cp_two_cross.T_dependent_property_integral_over_T(400.0, 500.0), expected_3seg_over_T, rtol=1e-12)
    # Cross-check against numerical quadrature of pointwise T_dependent_property
    assert_close(
        cp_two_cross.T_dependent_property_integral(400.0, 500.0),
        float(quad(cp_two_cross.T_dependent_property, 400.0, 500.0, points=[420.0, 460.0])[0]),
        rtol=1e-10,
    )
    assert_close(
        cp_two_cross.T_dependent_property_integral_over_T(400.0, 500.0),
        float(quad(lambda T: cp_two_cross.T_dependent_property(T) / T, 400.0, 500.0, points=[420.0, 460.0])[0]),
        rtol=1e-10,
    )

    # Negative slope crossing both bounds in reverse order (max then min)
    # f(T) = -0.5*T + 250 -> f(400)=50, f(420)=40, f(460)=20, f(500)=0
    cp_neg_slope = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [-0.5, 250.0]),
        extrapolation="linear",
        extrapolation_min=20.0,
        extrapolation_max=40.0,
    )
    expected_neg = 40.0 * 20.0 + 0.5 * (40.0 + 20.0) * 40.0 + 20.0 * 40.0
    expected_neg_over_T = (
        40.0 * log(420.0 / 400.0)
        - 0.5 * 40.0 + 250.0 * log(460.0 / 420.0)
        + 20.0 * log(500.0 / 460.0)
    )
    assert_close(cp_neg_slope.T_dependent_property_integral(400.0, 500.0), expected_neg, rtol=1e-12)
    assert_close(cp_neg_slope.T_dependent_property_integral_over_T(400.0, 500.0), expected_neg_over_T, rtol=1e-12)

    # Real subclass with DEFAULT_EXTRAPOLATION_MIN > 0 (ThermalConductivityLiquid = 1e-4)
    kl = ThermalConductivityLiquid(
        poly_fit=(300.0, 400.0, [-1e-3, 0.45]),  # k(400)=0.05, crosses 1e-4 at T=449.9
        extrapolation="linear",
    )
    assert_close(kl.T_dependent_property(500.0), kl.DEFAULT_EXTRAPOLATION_MIN)
    T_cross_kl = 400.0 + (kl.DEFAULT_EXTRAPOLATION_MIN - 0.05) / (-1e-3)
    assert_close(
        kl.T_dependent_property_integral(400.0, 500.0),
        float(quad(kl.T_dependent_property, 400.0, 500.0, points=[T_cross_kl])[0]),
        rtol=1e-10,
    )
    assert_close(
        kl.T_dependent_property_integral_over_T(400.0, 500.0),
        float(quad(lambda T: kl.T_dependent_property(T) / T, 400.0, 500.0, points=[T_cross_kl])[0]),
        rtol=1e-10,
    )


def test_extrapolate_integral_bounds_constant_and_split():
    from thermo import HeatCapacityGas

    # Constant extrapolation clipped by both extrapolation_min and extrapolation_max
    cp_const = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.1, 10.0]),  # f(300)=40, f(400)=50
        extrapolation="constant",
        extrapolation_min=42.0,
        extrapolation_max=48.0,
    )
    assert_close(cp_const(250.0), 42.0)
    assert_close(cp_const(450.0), 48.0)
    assert_close(cp_const.T_dependent_property_integral(200.0, 300.0), 42.0 * 100.0, rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral_over_T(200.0, 300.0), 42.0 * log(300.0 / 200.0), rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral(400.0, 500.0), 48.0 * 100.0, rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral_over_T(400.0, 500.0), 48.0 * log(500.0 / 400.0), rtol=1e-12)

    # Spanning low-extrap + in-range + high-extrap (forward and reversed)
    in_range_int = 0.5 * (40.0 + 50.0) * 100.0
    in_range_over_T = 0.1 * 100.0 + 10.0 * log(400.0 / 300.0)
    expected_span = 42.0 * 100.0 + in_range_int + 48.0 * 100.0
    expected_span_over_T = 42.0 * log(300.0 / 200.0) + in_range_over_T + 48.0 * log(500.0 / 400.0)
    assert_close(cp_const.T_dependent_property_integral(200.0, 500.0), expected_span, rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral_over_T(200.0, 500.0), expected_span_over_T, rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral(500.0, 200.0), -expected_span, rtol=1e-12)
    assert_close(cp_const.T_dependent_property_integral_over_T(500.0, 200.0), -expected_span_over_T, rtol=1e-12)

    # Split extrapolation ("constant|linear") spanning [250, 500] (forward and reversed)
    cp_split = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.1, 10.0]),
        extrapolation="constant|linear",
        extrapolation_min=42.0,
        extrapolation_max=55.0,
    )
    high_int = 5375.0
    high_over_T = 5.0 + 10.0 * log(450.0 / 400.0) + 55.0 * log(500.0 / 450.0)
    expected_split = 42.0 * 50.0 + in_range_int + high_int
    expected_split_over_T = 42.0 * log(300.0 / 250.0) + in_range_over_T + high_over_T
    assert_close(cp_split.T_dependent_property_integral(250.0, 500.0), expected_split, rtol=1e-12)
    assert_close(cp_split.T_dependent_property_integral_over_T(250.0, 500.0), expected_split_over_T, rtol=1e-12)
    assert_close(cp_split.T_dependent_property_integral(500.0, 250.0), -expected_split, rtol=1e-12)
    assert_close(cp_split.T_dependent_property_integral_over_T(500.0, 250.0), -expected_split_over_T, rtol=1e-12)


def test_extrapolate_integral_bounds_edge_cases():
    from fluids.numerics import quad

    from thermo import HeatCapacityGas

    # Zero slope with linear extrapolation and bound
    cp_flat = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.0, 30.0]),
        extrapolation="linear",
        extrapolation_min=45.0,
    )
    assert_close(cp_flat.T_dependent_property_integral(400.0, 500.0), 45.0 * 100.0, rtol=1e-12)
    assert_close(cp_flat.T_dependent_property_integral_over_T(400.0, 500.0), 45.0 * log(500.0 / 400.0), rtol=1e-12)

    # Equal min and max bounds collapse to constant value
    cp_eq_bounds = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.1, 10.0]),
        extrapolation="linear",
        extrapolation_min=55.0,
        extrapolation_max=55.0,
    )
    assert_close(cp_eq_bounds.T_dependent_property_integral(400.0, 500.0), 55.0 * 100.0, rtol=1e-12)
    assert_close(cp_eq_bounds.T_dependent_property_integral_over_T(400.0, 500.0), 55.0 * log(500.0 / 400.0), rtol=1e-12)

    # in_range="low"/"high" on bounded analytical linear and constant paths
    cp_lin = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.1, 10.0]),
        extrapolation="linear",
        extrapolation_max=45.0,
    )
    # Using low tangent f(T)=0.1*T+10 on [320, 380]: linear 42->45 on [320, 350], flat 45 on [350, 380]
    expected_in_range = 0.5 * (42.0 + 45.0) * 30.0 + 45.0 * 30.0
    expected_in_range_over_T = 0.1 * 30.0 + 10.0 * log(350.0 / 320.0) + 45.0 * log(380.0 / 350.0)
    assert_close(cp_lin.extrapolate_integral(320.0, 380.0, cp_lin.method, in_range="low"), expected_in_range, rtol=1e-12)
    assert_close(
        cp_lin.extrapolate_integral_over_T(320.0, 380.0, cp_lin.method, in_range="low"),
        expected_in_range_over_T,
        rtol=1e-12,
    )
    assert_close(cp_lin.extrapolate_integral(320.0, 380.0, cp_lin.method, in_range="high"), expected_in_range, rtol=1e-12)

    # Non-linear quad fallback forwards in_range and respects bounds
    obj_log = TDependentProperty(extrapolation="log(linear)", extrapolation_max=45.0)
    obj_log.add_method(f=lambda T: 0.1 * T + 10.0, Tmin=300.0, Tmax=400.0)
    quad_ref = float(quad(lambda T: obj_log.extrapolate(T, obj_log.method, "low"), 320.0, 360.0)[0])
    quad_ref_over_T = float(quad(lambda T: obj_log.extrapolate(T, obj_log.method, "low") / T, 320.0, 360.0)[0])
    assert_close(obj_log.extrapolate_integral(320.0, 360.0, obj_log.method, in_range="low"), quad_ref, rtol=1e-9)
    assert_close(
        obj_log.extrapolate_integral_over_T(320.0, 360.0, obj_log.method, in_range="low"),
        quad_ref_over_T,
        rtol=1e-9,
    )

    # Inverted bounds (extrapolation_min > extrapolation_max) match extrapolate() precedence
    # extrapolate() checks min first, elif max: val < 60 -> 60, val >= 60 -> 50
    cp_inv = HeatCapacityGas(
        poly_fit=(300.0, 400.0, [0.5, -150.0]),  # f(400)=50, crosses 60 at T=420
        extrapolation="linear",
        extrapolation_min=60.0,
        extrapolation_max=50.0,
    )
    assert_close(cp_inv(410.0), 60.0)
    assert_close(cp_inv(430.0), 50.0)
    assert_close(cp_inv.T_dependent_property_integral(400.0, 500.0), 60.0 * 20.0 + 50.0 * 80.0, rtol=1e-12)
    assert_close(
        cp_inv.T_dependent_property_integral_over_T(400.0, 500.0),
        60.0 * log(420.0 / 400.0) + 50.0 * log(500.0 / 420.0),
        rtol=1e-12,
    )

    # Negative temperature and straddling range rejected on direct calls
    with pytest.raises(ValueError):
        cp_lin.extrapolate_integral(100.0, -5.0, cp_lin.method)
    with pytest.raises(ValueError):
        cp_lin.extrapolate_integral_over_T(100.0, -5.0, cp_lin.method)
    with pytest.raises(ValueError):
        cp_lin.extrapolate_integral(500.0, 350.0, cp_lin.method)
    with pytest.raises(ValueError):
        cp_lin.extrapolate_integral_over_T(500.0, 350.0, cp_lin.method)


