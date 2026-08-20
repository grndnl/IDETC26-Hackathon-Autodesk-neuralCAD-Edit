# M4X / ARGUS — Public-48 scores

Condition `portfolio_argus`, 48/48 requests produced geometry.
Computed by `experiments/public48/score.py`, which calls the organizers'
`src/utils/evals_diff` and `src/utils/evals_feature_geometric` metric code.
Every one of the 48 requests is averaged; a missing or unscorable edit counts 0.0.

## Means over all 48 requests

| system | Diff F1 | Volume F1 | Chamfer similarity | produced |
|---|---|---|---|---|
| **M4X / ARGUS** | **0.2681** | **0.8761** | **0.9690** | 48/48 |
| no_edit_source | 0.0625 | 0.8994 | 0.9709 | 48/48 |
| claude-sonnet-4.5_cadquery-script | 0.0471 | 0.2030 | 0.3097 | 16/48 |
| gemini-3-pro_cadquery-script | 0.0906 | 0.4342 | 0.5104 | 29/48 |
| gpt-5.2_cadquery-script | 0.1836 | 0.8500 | 0.9677 | 48/48 |

Reference rows are the frozen measurements in `experiments/public48/_seed/`,
computed with the same metric code over the same 48 requests.

## Per-difficulty means

| difficulty | n | Diff F1 | Volume F1 | Chamfer |
|---|---|---|---|---|
| easy | 16 | 0.3846 | 0.9354 | 0.9805 |
| hard | 16 | 0.1933 | 0.8478 | 0.9543 |
| medium | 16 | 0.2264 | 0.8451 | 0.9721 |

## Which route produced the published candidate

| route | cases | mean Diff F1 | share of total Diff F1 |
|---|---|---|---|
| script | 21 | 0.2240 | 36.5% |
| typed_focused | 7 | 0.5431 | 29.5% |
| typed_direct | 10 | 0.3365 | 26.1% |
| none | 2 | 0.5000 | 7.8% |
| passthrough | 8 | 0.0000 | 0.0% |

## Per-request scores

| # | request_id | difficulty | title | route | Diff F1 | Volume F1 | Chamfer |
|---|---|---|---|---|---|---|---|
| 1 | `3YH2WFSRM22W7DKT_1769773134.1453462` | easy | Red-platform relief holes | script | 0.0701 | 0.7891 | 0.9807 |
| 2 | `3YH2WFSRM22W7DKT_1769773335.525203` | medium | Retaining heads on long pins | typed_direct | 0.9354 | 0.9973 | 0.9849 |
| 3 | `3YH2WFSRM22W7DKT_1769773481.491738` | hard | Link-arm long-hole profile | script | 0.3439 | 0.9109 | 0.9833 |
| 4 | `B7A2N74ZJBF9MZHU_1770166308.11235` | easy | Spanner cutout depth | passthrough | 0.0000 | 0.9803 | 0.9918 |
| 5 | `B7A2N74ZJBF9MZHU_1770166901.871316` | medium | Cylindrical hole to hex through-cut | script | 0.9767 | 0.9998 | 0.9931 |
| 6 | `B7A2N74ZJBF9MZHU_1770167800.9857888` | hard | Symmetric plateau and TOP text | typed_direct | 0.3019 | 0.9897 | 0.9927 |
| 7 | `3YH2WFSRM22W7DKT_1769176912.388391` | easy | Bearing pin | script | 0.3581 | 0.9704 | 0.9925 |
| 8 | `3YH2WFSRM22W7DKT_1769177020.525719` | medium | Weight-reduction cutouts | typed_direct | 0.0189 | 0.7602 | 0.9897 |
| 9 | `3YH2WFSRM22W7DKT_1769177116.6129558` | hard | Hook locking mechanism | script | 0.1078 | 0.9867 | 0.9937 |
| 10 | `F332D3FXML85WLR2_1770204558.429523` | easy | Blade missing-edge radius | typed_focused | 0.9571 | 0.9995 | 0.9946 |
| 11 | `F332D3FXML85WLR2_1770204696.542443` | medium | Two contour-matched covers | script | 0.9969 | 0.9996 | 0.9943 |
| 12 | `F332D3FXML85WLR2_1769607142.566352` | hard | Third rotor blade | script | 0.8219 | 0.9457 | 0.9925 |
| 13 | `B7A2N74ZJBF9MZHU_1770169445.8914912` | easy | Heatbreak lower chamfer | typed_focused | 0.0000 | 0.9999 | 0.9890 |
| 14 | `B7A2N74ZJBF9MZHU_1770169718.2982779` | medium | Nozzle height reduction | typed_focused | 0.0000 | 0.9986 | 0.9888 |
| 15 | `B7A2N74ZJBF9MZHU_1770169975.851399` | hard | Cyclops four-point mount | typed_focused | 0.3077 | 0.9991 | 0.9890 |
| 16 | `F332D3FXML85WLR2_1770208282.204381` | easy | Whistle missing-side rounding | typed_direct | 0.0000 | 0.8920 | 0.9863 |
| 17 | `F332D3FXML85WLR2_1770208371.265217` | medium | Whistle rope ring | passthrough | 0.0000 | 0.9762 | 0.9882 |
| 18 | `F332D3FXML85WLR2_1770208398.300075` | hard | Whistle symmetric refinish | passthrough | 0.0000 | 0.7767 | 0.9842 |
| 19 | `ZK22J6VYRKQ2RTFD_1758875163.609787` | easy | Bracket hole chamfers | typed_focused | 0.6513 | 0.9984 | 0.9892 |
| 20 | `ZK22J6VYRKQ2RTFD_1758873912.731081` | medium | Bracket support rib | script | 0.0010 | 0.9344 | 0.9827 |
| 21 | `ZK22J6VYRKQ2RTFD_1758874422.1403751` | hard | Bracket connecting hole and grooves | typed_direct | 0.6247 | 0.9900 | 0.9887 |
| 22 | `B7A2N74ZJBF9MZHU_1770174133.012106` | easy | Coffee-machine black lever | typed_focused | 0.9287 | 0.9999 | 0.9853 |
| 23 | `B7A2N74ZJBF9MZHU_1770174308.67968` | medium | Coffee-machine button pair | typed_direct | 0.0000 | 0.9999 | 0.9847 |
| 24 | `B7A2N74ZJBF9MZHU_1770174519.556716` | hard | Coffee-machine lower-back opening | script | 0.0000 | 0.9837 | 0.9835 |
| 25 | `4S7JQK6ZQMAD25GL_1758863141.735564` | easy | Mouse wheel-slot fillet | typed_focused | 0.9572 | 0.9999 | 0.9897 |
| 26 | `4S7JQK6ZQMAD25GL_1758863286.214549` | medium | Mouse click-button pair | script | 0.0140 | 0.9841 | 0.9851 |
| 27 | `4S7JQK6ZQMAD25GL_1758863403.376244` | hard | Mouse sliding switch | script | 0.0810 | 0.9975 | 0.9889 |
| 28 | `SUJ2G2UMJQR7PMBX_1759209917.917027` | easy | Front-center fillet to chamfer | none | 1.0000 | 1.0000 | 0.9916 |
| 29 | `SUJ2G2UMJQR7PMBX_1759209987.785593` | medium | Round gear edges to spur teeth | typed_direct | 0.5739 | 0.9968 | 0.9915 |
| 30 | `SUJ2G2UMJQR7PMBX_1759210049.432666` | hard | Flower drive to hex drive | script | 0.0000 | 0.9876 | 0.9913 |
| 31 | `3YH2WFSRM22W7DKT_1769174947.8063738` | easy | Mirror and merge | passthrough | 0.0000 | 0.6693 | 0.8627 |
| 32 | `3YH2WFSRM22W7DKT_1769175216.745646` | medium | Bearing plus seven radial copies | script | 0.0001 | 0.1372 | 0.7932 |
| 33 | `3YH2WFSRM22W7DKT_1769175629.871246` | hard | Four pot cylinders and supports | script | 0.0910 | 0.3933 | 0.9417 |
| 34 | `F332D3FXML85WLR2_1769424096.996583` | easy | All-edge R0.2 rounding | passthrough | 0.0000 | 0.9871 | 0.9879 |
| 35 | `F332D3FXML85WLR2_1770205912.1187751` | medium | Perimeter flange and four holes | script | 0.0945 | 0.3647 | 0.9643 |
| 36 | `F332D3FXML85WLR2_1770206307.074256` | hard | Scale, draft, rounds, and bosses | passthrough | 0.0000 | 0.0018 | 0.5711 |
| 37 | `SUJ2G2UMJQR7PMBX_1759203600.26663` | easy | Radiator inlet and outlet ports | passthrough | 0.0000 | 0.9963 | 0.9875 |
| 38 | `SUJ2G2UMJQR7PMBX_1759203664.9815512` | medium | Radiator top/bottom slot pattern | none | 0.0000 | 0.9986 | 0.9875 |
| 39 | `SUJ2G2UMJQR7PMBX_1759203739.2515829` | hard | Radiator filling system and cap | passthrough | 0.0000 | 0.9864 | 0.9847 |
| 40 | `4E22SJE7QVTSP2E3_1758737060.465216` | easy | Vertical slot through-cut | script | 0.0196 | 0.8243 | 0.9816 |
| 41 | `4E22SJE7QVTSP2E3_1758737118.288898` | medium | Insert screws in both holes | script | 0.0063 | 0.9548 | 0.9885 |
| 42 | `4E22SJE7QVTSP2E3_1758737238.499021` | hard | Top-mounted fixation rod | typed_direct | 0.0000 | 0.9061 | 0.9396 |
| 43 | `B7A2N74ZJBF9MZHU_1770171470.1448698` | easy | Frame height increase | script | 0.3021 | 0.8627 | 0.9936 |
| 44 | `B7A2N74ZJBF9MZHU_1770171700.697783` | medium | Replace largest frame radius | script | 0.0053 | 0.4482 | 0.9548 |
| 45 | `B7A2N74ZJBF9MZHU_1770172545.5244548` | hard | Bottom support step | script | 0.1801 | 0.7104 | 0.9592 |
| 46 | `3YH2WFSRM22W7DKT_1769779150.98797` | easy | Copy stand, remove cordholder, trim feet | typed_direct | 0.9098 | 0.9978 | 0.9843 |
| 47 | `3YH2WFSRM22W7DKT_1769783385.069543` | medium | Remove handle-coffeepot collision | typed_direct | 0.0000 | 0.9708 | 0.9816 |
| 48 | `3YH2WFSRM22W7DKT_1769782403.586036` | hard | Europlug replacement | script | 0.2324 | 0.9992 | 0.9848 |
