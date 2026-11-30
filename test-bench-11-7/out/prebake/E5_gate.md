# E5 gate — R5 alone vs e5_ctl (A3+B5)

## §4.1 precision on removals
- removals: 25 rows ({'R5': 25}), geometric precision 0.640 (16/25): each removed row's tailset is projected onto the clip's water plane; a row landing behind the dock edge (world x < 0) means the body was still over the dock, so the window closed inside the flight (imprecise)
- imprecise rows: 192025_camera0@116 (world x -15.72 ft), 192025_camera0@117 (world x -15.89 ft), 192025_camera0@118 (world x -16.53 ft), 192025_camera0@119 (world x -16.72 ft), 192025_camera0@120 (world x -15.85 ft), 192025_camera0@134 (world x -16.36 ft), 192025_camera0@145 (world x -15.97 ft), 192025_camera0@148 (world x -14.84 ft), 192240_camera1@117 (world x -2.54 ft)
- removal classes: 12 clips; stationary land-side blob 192025_camera0 (8 rows, y range 1.7 px, world x -16.72..-14.84 ft) — those rows are not the descent either, but the trainer sentence covers them, not R5's
- recall on the operator's break class (advisory, rows already deselected): 54/175 = 0.309
- must-not-remove (run-up): 0/96 accepted pre-launch rows fire (E5_metrics.json)

- the plan's mechanical judgement (30 removals rendered onto their frames) could NOT be produced on this host: the copies carry detections/manifest only, no video or frame store, and the source mp4 lives on the rig — precision above is the geometric proxy, not the contact sheet

## §4.2 mean, paired over stable cells
- control mean 15.167218 (n=375), arm mean 15.088924, Δ -0.078294 ± 0.320199 (sd 6.200619), CI95 [-0.7059, 0.5493], clip bootstrap [-1.029310846616173, 1.1114635707899085] over 78 clips, P(Δ<0) 0.592
- strictly down: yes

## §4.3 cell death
- dead cells 3 (never re-entered): 190832_camera0/4 (few_points), 195818_camera0/4 (no_crossing), 195818_camera0/6 (no_crossing)
- new cells 13 (reported, excluded from Δ): 192025_camera0/6, 192025_camera0/8, 192235_camera0/12, 192235_camera0/6, 192235_camera0/8, 192240_camera1/4, 192240_camera1/8, 192557_camera1/6, 192807_camera0/6, 193413_camera1/4, 193413_camera1/6, 195818_camera1/12, 195818_camera1/8
- harness carried-forward cells (NOT used): 3

## §4.4 score retention
- clips with baseline best-of-n <= 5 in that lose their score: 0

## §4.5 no-raw clips byte-identical
- 12/17 byte-identical; changed: 190832_camera0 (3 rows), 192025_camera0 (8 rows), 192235_camera0 (1 rows), 192503_camera0 (1 rows), 195818_camera0 (2 rows)

