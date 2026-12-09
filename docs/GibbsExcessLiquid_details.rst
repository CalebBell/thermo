Details of GibbsExcessLiquid Phase Model
========================================

.. contents:: :local:

There are lots of options that get called "ideal". The GibbsExcessLiquid object implements many of them, which means the configuration is complicated and the defaults may not act as expected.

Reusing a liquid model for temperature-pressure flashes
-------------------------------------------------------

For a low-pressure ethanol/water mixture, use NRTL activity coefficients for
the liquid and an ideal gas for the vapor. Load the binary parameters in the
same component order as the vapor pressures and mole fractions:

>>> from thermo import ChemicalConstantsPackage, FlashVL, GibbsExcessLiquid, IdealGas, NRTL
>>> from thermo.interaction_parameters import IPDB
>>> constants, properties = ChemicalConstantsPackage.from_IDs(["ethanol", "water"])
>>> zs = [0.3, 0.7]
>>> activity = NRTL(T=350.0, xs=zs,
...                 tau_bs=IPDB.get_ip_asymmetric_matrix("ChemSep NRTL", constants.CASs, "bij"),
...                 alpha_cs=IPDB.get_ip_asymmetric_matrix("ChemSep NRTL", constants.CASs, "alphaij"))
>>> liquid = GibbsExcessLiquid(T=350.0, zs=zs, VaporPressures=properties.VaporPressures,
...                            HeatCapacityGases=properties.HeatCapacityGases,
...                            GibbsExcessModel=activity, equilibrium_basis="Psat")
>>> gas = IdealGas(zs=zs, HeatCapacityGases=properties.HeatCapacityGases)
>>> flasher = FlashVL(constants, properties, gas=gas, liquid=liquid)

The temperatures and compositions passed to the constructors initialize the
models; they do not fix either phase at those conditions. Reuse the same
flasher for new temperatures or overall compositions. At atmospheric
pressure, heating this feed increases the vapor mole fraction (VF):

>>> for T in (355.0, 359.0):
...     result = flasher.flash(T=T, P=101325.0, zs=zs)
...     print(T, round(result.VF, 3))
355.0 0.121
359.0 0.54

At the same final temperature, a feed with less ethanol has a smaller vapor
fraction. The mole fractions of ethanol in the two equilibrium phases differ
from the overall mole fraction:

>>> result = flasher.flash(T=359.0, P=101325.0, zs=[0.2, 0.8])
>>> round(result.VF, 3)
0.252
>>> result.liquid0.zs[0] < 0.2 < result.gas.zs[0]
True
