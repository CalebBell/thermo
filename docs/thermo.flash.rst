Flash Calculations (thermo.flash)
=================================

.. automodule:: thermo.flash

Raoult's-law temperature-pressure flash
---------------------------------------

For an ideal liquid in equilibrium with an ideal gas, Raoult's law gives
:math:`K_i = y_i/x_i = P_i^{\mathrm{sat}}(T)/P`. Use ``IdealGas`` for
the vapor and ``GibbsExcessLiquid`` with ``IdealSolution`` for the liquid.
Set the liquid equilibrium basis to ``"Psat"`` to omit Poynting and
saturation-fugacity corrections.

The following example flashes an equimolar n-hexane/n-heptane feed. Pass
temperature in kelvin, pressure in pascals, and the overall **mole
fractions** as ``zs``. The pressure is between the bubble and dew
pressures at the specified temperature, so both phases are present.

.. code-block:: python

    from math import isclose

    from thermo import (
        ChemicalConstantsPackage,
        FlashVL,
        GibbsExcessLiquid,
        IdealGas,
        IdealSolution,
    )

    T, P = 350.0, 80_000.0
    zs = [0.5, 0.5]
    constants, correlations = ChemicalConstantsPackage.from_IDs(["hexane", "heptane"])

    gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)
    liquid = GibbsExcessLiquid(
        VaporPressures=correlations.VaporPressures,
        HeatCapacityGases=correlations.HeatCapacityGases,
        GibbsExcessModel=IdealSolution(T=T, xs=zs),
        equilibrium_basis="Psat",
    )
    state = FlashVL(constants, correlations, gas=gas, liquid=liquid).flash(
        T=T, P=P, zs=zs
    )

    beta = state.VF
    xs = state.liquid0.zs
    ys = state.gas.zs
    print("Vapor fraction:", beta)
    print("Liquid mole fractions:", xs)
    print("Vapor mole fractions:", ys)

    assert 0.0 < beta < 1.0
    for z, x, y in zip(zs, xs, ys):
        assert isclose(z, (1.0 - beta) * x + beta * y, abs_tol=1e-8)

For this feed, the vapor fraction is about 0.596. The vapor is richer in
n-hexane than the liquid, and the component balances recover the feed.

Use a model with suitable liquid activity coefficients or vapor fugacity
coefficients when the ideal-phase assumptions do not describe the system.
