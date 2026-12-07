# CMAS reactivity trend used as the validation target

Reported behaviour of RE silicates against CMAS melts (calcium-magnesium-alumino-silicate)
at about 1200-1400 C:

* Larger RE cations stabilise the Ca2RE8(SiO4)6O2 oxyapatite. Gd- and Y-silicates form apatite
  quickly and in large amounts. Yb and Lu silicates form less of it or none, and dissolve into
  the melt more slowly.
  - Poerschke, Jackson & Levi, Annu. Rev. Mater. Res. 47 (2017) 297 (review)
  - Turcer, Krause et al., Scripta Mater. / J. Eur. Ceram. Soc. (2018), Yb2Si2O7 vs Y2Si2O7
  - Stolzenburg et al., Surf. Coat. Technol. (2015), Yb/Y disilicates

Expected reactivity order for the disilicates (most to least reactive):
**Gd > Y >= Er > Yb >= Lu**. In general, reactivity should rise with RE3+ ionic radius.

How the check works: compute the Spearman correlation between the 1573 K worst-case reaction
energy (more negative = more reactive) and the Shannon CN8 radius, within one family. The trend
is reproduced if rho <= -0.5 and Yb and Lu sit in the less-reactive half of their family.
