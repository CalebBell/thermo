import matplotlib.pyplot as plt
from numpy import linspace

from thermo import (ChemicalConstantsPackage, FlashPureVLS, IAPWS95Gas,
                    IAPWS95Liquid, iapws_constants, iapws_correlations)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

names = ["water", "ethanol", "acetone"]
constants, properties = ChemicalConstantsPackage.from_IDs(names)
temperatures = linspace(300.0, 370.0, 41)
for name, psat in zip(names, properties.VaporPressures):
    ax1.semilogy(temperatures, [psat(T)/1000.0 for T in temperatures], label=name)
ax1.set(title="Pure-component vapor pressures", xlabel="Temperature (K)",
        ylabel="Saturation pressure (kPa)")
ax1.legend()

steam = FlashPureVLS(iapws_constants, iapws_correlations, gas=IAPWS95Gas(T=500, P=5e5),
                     liquids=[IAPWS95Liquid(T=300, P=1e5)], solids=[])
reference = steam.flash(T=500.0, P=5e5)
pressures = linspace(4.5e5, 6.5e5, 41)
ax2.plot([steam.flash(P=P, VF=0).T for P in pressures], pressures/1000.0,
         label="Liquid–vapor coexistence")
for key, value, label in [("V", reference.V(), "Isochore"),
                          ("H", reference.H(), "Isenthalp"),
                          ("S", reference.S(), "Isentrope")]:
    temperatures = [steam.flash(P=P, **{key: value}).T for P in pressures]
    ax2.plot(temperatures, pressures/1000.0, label=label)
ax2.plot(reference.T, reference.P/1000.0, "ko", markersize=4)
ax2.set(title="Water (IAPWS-95)", xlabel="Temperature (K)", ylabel="Pressure (kPa)")
ax2.legend()
