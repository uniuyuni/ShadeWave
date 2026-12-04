# R90c round 2 (verify; saved by the lead from the hand-back). Raw numbers: r2/results.json; crops r2/.
No candidate passes the audit whole-band line: all fix only the hook (flare notch); none touches the top-left corner arm or the top-edge ring
(different cause: hue drift at the same lightness, R89e/R90). Best: olip k.9 (+isos for the bottom edge).
hook left/still: isos .59/.81, olip .44/.50, olip+isos .36/.38, tone_extra .51/.53, ramp .51/.55, os085 .37/.34. top left .89-1.01, top longest band 345 px everywhere.
glass mid p99: olip .109, olip+isos .137, tone_extra .269, ramp .314, os085 .298 (limit .25). grow <= .001, far p99 <= .209 for all.
+isos variants inherit IMGP1322 near .152/.504; only +isos pass the bottom dip (.028). No ridge/pale patch for olip; new white 1 (36 with isos).
Flare-zone local contrast after/before: current .60, isos .52, olip+isos .50, os085 .46 (uncalibrated metric). Not tested: other kappa, darkening, other strengths, other images.
