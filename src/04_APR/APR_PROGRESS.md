# APR 進度

工具：IC Compiler II W-2024.09-SP2，在 server 的 `04_APR` 逐行執行，不直接 source 整支腳本。

**目前以 `04_APR/CHIP` 的 `fill3` 為準（2026-12-27），GDS 是 `CHIP_F3.gds`。** 過程看「重排 bump」那一段。重做之前先看「踩過的坑」。

**2026-12-27 21:11 起，`04_APRv2` 改名成 `04_APR`，舊版（`CHIP_R4`、`CHIP_F5.gds`）已刪除。** 下面紀錄裡的 `04_APRv2` 就是現在的 `04_APR`，`04_APR` 是已經刪掉的舊版。

| 步驟 | 狀態 |
|---|---|
| 01–05 | 完成，1 GHz setup / hold 0 違反 |
| 06 DFM、補 dummy | 完成 |
| 07–08 輸出 | 完成 |
| ICV DRC、天線 | 都是 CLEAN，沒有 waive |
| Post-sim 1 GHz | 28 / 28 通過（只跑 maximum） |
| ICV LVS（cell 當黑盒子） | 元件、線、對外接腳全部對上；井區接腳無法比對，見 LVS 段落 |

## 輸入檔（2026-12-23 更新）

- `CHIP.v`：今天 14:22 的合成結果，和 `02_SYN/Netlist/CHIP_syn.v` 完全相同。
- `mcmm/CHIP.sdc`：今天的 `CHIP_syn.sdc`，拿掉 `set_ideal_network [get_ports clk]`，因為 CTS 要做真正的 clock tree。重新合成後換檔時，要再拿掉一次。
- 9/28 的舊 netlist 和舊 SDC 已刪除。

## 01 design setup（2026-12-23 18:25–18:31）

| 指令 | 結果 |
|---|---|
| `create_lib` | 成功，只有技術檔的 warning |
| `report_ref_lib` | 4 個參考 library 都已開啟 |
| `read_verilog` | 成功，26 個 top port，426,514 個 instance |
| `link_block` | 成功（這行由使用者輸入） |
| `source CHIP.upf` | 成功 |
| `read_parasitic_tech` ×2 | `rcworst`、`rcbest` 都已載入 |
| `set_attribute` ×5 | 成功（site、M1 offset、繞線方向） |
| `report_ignored_layers` | 沒有限制繞線層 |
| `source CHIP.mcmm.tcl` | 完成，`Mfunc:max` 看 setup，`Mfunc:min` 看 hold |
| `report_mode` | 兩個 scenario 都是 active |
| `save_block`、`save_lib` | 成功 |

存檔前的 log 沒有 `Error`。

可以忽略的 warning：

- `CSTR-022`（28 次）：ICC2 不支援 `set_driving_cell -library`。
- `CSTR-011`：ICC2 不支援 `set_max_fanout`，這行會被忽略。
- `TLUP-035`：寄生參數檔太大，不會複製進 library，之後仍從原位置讀取。
- `Redefining clock 'clk'`：兩個 scenario 各讀一次同一份 SDC。

## 01 之後的修正（2026-12-23 18:32–18:35）

這些指令只在 ICC2 裡執行，沒有寫進腳本。重跑 01 的話，要在 `source ./mcmm/CHIP.mcmm.tcl` 之後補上：

```tcl
set_temperature -40 -corners max
set_temperature 125 -corners min
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
set pp [get_object_name [get_pins -physical_context */VDDPST]]
connect_supply_net VDDPST -ports $pp
```

### 1. corner 溫度：已修正

SDC 裡 DC 寫出的 `set_operating_conditions` 比 corner 檔更晚載入，蓋掉了溫度，讓同一個 corner 混用 -40°C 和 125°C。現在和 DC 一致：max 都是 -40°C，min 都是 125°C，已用 `report_pvt` 確認。

### 2. pad 的 IO 電壓：設定已加，尚未生效

- `VDDPST` 的電壓已設定，26 顆 pad 的 `VDDPST` 腳也用 `connect_supply_net` 接上，指令都成功。
- `report_pvt` 仍把 pad 的 IO 電壓當成 core 電壓，min corner 的 pad 還是用慢速資料。推測要等 UPF commit 後才會更新（`01_design_setup.tcl` 的 `commit_upf` 是註解掉的）。
- 直接用 `connect_pg_net -net VDDPST` 會失敗，因為這條 net 還沒在實體上建立。
- 02 的 `pns.tcl` 執行 `connect_pg_net` 後，再跑一次 `report_pvt` 確認。在 placement 之前一定要解決。
- 02 會新增 power pad，它們的 `VDDPST` 腳也要確認有接到正確的 net。

## 02 design planning（2026-12-23 18:38 開始）

| 指令 | 結果 |
|---|---|
| `initialize_floorplan -core_utilization 0.5 -honor_pad_limit -core_offset {233.864}` | 成功 |

- die：1819.258 × 1819.008 µm
- core：1351.530 × 1351.296 µm
- 利用率 50.01%：SRAM 約 40%，standard cell 約 10%
- `NDMUI-276`：233.864 不是 FinFET Y 格點 0.048 的整數倍，工具已把 Y 方向的下緣對齊到 233.856。
- 目前編輯的 block 是 `CHIP.design`。GUI 標題會顯示最後一次 `save_block -as` 的名稱，以 `current_block` 為準。

### 建立 IO（2026-12-23 18:42–18:44）

pad 腳本和 `CHIP.io` 以 server 版為準，和本機 repo 的版本不同（server 用 6 顆 core power，本機是 8 顆）。

| 指令 | 結果 |
|---|---|
| `create_io_ring`、corner pad、power pad、`set_signal_io_constraints` | 成功 |
| 第二次 `initialize_floorplan` | 成功，die 尺寸和利用率都沒變 |
| 重建 IO ring、擺四個 corner pad、設定方向、載入順序 | 成功 |
| `create_bump_array` | 成功，196 顆（14 × 14） |
| `place_io` | 成功 |

第二次加 corner pad 時沒有 source `create_corner_pad.tcl`，改成逐行輸入並跳過 `create_cell`。四顆 corner pad 在第二次初始化後還在，重複建立會報錯。

`check_io_placement` 結果：

- 重疊、bump 指派、順序、未擺放、翻轉、最小間距：都沒有違規。
- 空隙：補 filler 前，36 顆 pad 旁邊都有空隙；補完後已清除。

各邊的 pad（訊號 26、core power 6、IO power 4，另有 4 顆 corner）：

| 邊 | 訊號 | core power | IO power |
|---|---|---|---|
| 左 | 7 | 0 | 1 |
| 上 | 7 | 3 | 1 |
| 右 | 6 | 0 | 1 |
| 下 | 6 | 3 | 1 |

### IO filler 與存檔（2026-12-23 18:49–18:50）

| 指令 | 結果 |
|---|---|
| `create_io_filler_cells` | 成功 |
| `check_io_placement` | `No violation has been found` |
| `set_fixed_objects` | 成功，固定 1612 個 IO 物件（pad、corner、bump、filler） |
| `save_block`、另存 `die_init`、`save_lib` | 成功 |

### 擺 SRAM（2026-12-23 18:52–18:56）

| 指令 | 結果 |
|---|---|
| 三個 `create_keepout_margin`、`macro_app_options.tcl` | 成功 |
| `create_placement -floorplan` | 成功，SRAM 重疊 0，placement violation 0 |
| `report_congestion -rerun_global_router` | 成功，global route 約 12 分鐘（單一 thread）。腳本排在固定 SRAM 之後，這裡提早跑 |

- 160 顆 SRAM 都靠 core 四周，中間留給標準元件。
- Weight Memory 64 顆在右側；Unified Buffer 96 顆在左上和下方。

壅塞（還沒有電源網路，結果偏樂觀）：

| 方向 | overflow 總量 | 溢出的 GRC |
|---|---|---|
| 兩個方向 | 8230 | 5341（0.03%） |
| 水平 | 7001 | 4392（0.04%） |
| 垂直 | 1229 | 949（0.01%） |

- 分層來看，AP 佔 6794 / 7882（約 86%），M5–M8 幾乎是 0，M1–M4 合計 675。
- 壅塞圖上看得到的溢出都在上下兩排 IO pad 上，core 內和 SRAM 之間沒有看到。是哪些 net 造成的還沒查。
- 電源網路完成後要再跑一次。

UPF 與 pad 電源：

- `create_placement` 自動 commit 了 UPF，並回報 20 處 netlist change / disconnection（UPF-073）。log 沒有列出是哪 20 處，尚未查明。
- commit 後重跑 `report_pvt`，26 顆 pad 的 IO 電壓仍然不對。
- 抽查 `ipad_clk`、`io_power1`、`core_power1`，`VDD`、`VSS`、`VDDPST` 都還沒接到 net。
- `pns.tcl` 第一行的 `connect_pg_net` 會接電源腳。之前的 `connect_supply_net` 只做了 26 顆訊號 pad，後來加的 10 顆 power pad 沒有做。執行 `pns.tcl` 前要先補，接完要確認 `VDDPST` 沒有被接到 `VDD`。

### 固定 SRAM 到 before_pns（2026-12-23 22:51–23:13）

| 指令 | 結果 |
|---|---|
| `check_finfet_grid` | `No violation found` |
| `set_fixed_objects $all_macros` | 成功，160 顆都是 fixed |
| `create_boundary_cells.tcl` | 放了 269,409 顆，15 處放不下（CHF-115） |
| `create_tap_cells.tcl` | 放了 41,319 顆 |
| `create_placement -incremental` | 成功，約 15 分鐘 |
| `report_congestion -rerun_global_router` | 跳過，改在電源網路完成後跑 |
| `save_block`、另存 `before_pns`、`save_lib` | 成功 |

待追蹤：

- CHF-115：15 處各缺 1 格（0.09 µm），原因是最小 VT 寬度規則。06 填 filler 後，要用 DRC 確認這些位置。
- OPT-069：SRAM 的 `WTSEL[0]`、`RTSEL[0]` 沒有接上 tie cell，因為 SRAM 的電源腳還沒接。抽查一顆 SRAM，邏輯值正確（`TSEL = 01`，和 netlist 一致）。電源接好後的下一次 `create_placement -incremental` 要確認這個警告消失。
- ICC2 目前只用 1 個 thread。

### 電源網路第 1 段：接電源腳（2026-12-23 23:21–23:26）

| 指令 | 結果 |
|---|---|
| `connect_supply_net VDDPST -ports <1390 根腳>` | 成功。power pad 10、corner 4、IO filler 1376；26 顆訊號 pad 在 01 已設定 |
| `connect_pg_net` | 成功：VDD 739169、VSS 739009、VDDPST 1416 根 |
| `set_voltage 1.62 -corners max -object_list VDDPST` | 成功 |
| `set_voltage 1.98 -corners min -object_list VDDPST` | 成功 |
| `save_block`、`save_lib` | 存在 `CHIP.design`，`before_pns` 沒有動 |

檢查：

- 1416 根 `VDDPST` 腳都接到 `VDDPST`，沒有接到 `VDD`。
- 36 顆 pad 的 `VDD`、`VSS` 都接對。
- 160 顆 SRAM 的 `VDD`、`VDDM` 接 `VDD`，`VSS` 接 `VSS`。`VDD_i`、`VDDM_i` 沒接，從名稱看是 SRAM 內部電源。
- `report_pvt`：電壓不符的 cell 從 26 降到 0。

重跑時要注意：`VDDPST` 的 `set_voltage` 在 01 下過，但當時沒有生效。要在 `connect_pg_net` 之後再下一次。

待追蹤：

- `report_pvt` 有 14 個輸入 port 的 driving cell 電壓不符。SDC 用 core 標準元件（`BUFFD4`、`DFQD1`）推動 1.62 V 的 pad 輸入。
- SDC 的輸出負載是 0.000957521，相當於晶片內部的小負載，不是 pad 外部的負載。
- 20 條 power pad 到 bump 的 net（`_default_rdl_*`）沒有接到電源腳，數量和之前 UPF commit 的 20 處變更相同，可能是同一件事。做 RDL 時要確認 power bump 有接上。
- N-well、P-well 腳各 695740 根沒接。06 的腳本有接 `VBP`、`VBN` 的指令，但被註解掉。

### 電源網路第 2 段：power ring（2026-12-23 23:30–23:42）

設定和 `pns.tcl` 相同：M3/M4、M5/M6、M7/M8 三組，每組 34 圈，線寬 2、間距 2、偏移 15 µm。34 個 net 名稱用變數 `$rn` 代替。

| 檢查 | 結果 |
|---|---|
| `compile_pg` | 成功，408 條線、16184 個 via |
| ring 範圍 | x 84.864–1734.394，y 84.856–1734.152 |
| 和 pad 的距離 | 約 35 µm（pad 內緣 49.968），離 corner 約 6 µm |
| `check_pg_missing_vias` | 0 |
| `check_pg_drc`，只看四邊 ring 區域 | `No errors found` |
| `save_block`、`save_lib` | 存在 `CHIP.design` |

整顆晶片的 `check_pg_drc` 有 2,850,658 個錯誤，都不是 ring 造成的：

- M1 約 278 萬個：加 `-ignore_std_cells` 後全部消失，是標準元件還沒 legalize。03 之後要再檢查。
- M4 間距 66,560 個：全部在 SRAM 內，每顆 416 個。之後做 strap 時以 66,560 當基準，超過才是新增的錯誤。最後要用 ICV 的 DRC 確認是不是真的錯誤。

server 的 `pns.tcl` 和本機不同：補 SRAM 浮接電源腳的 5 行沒有被註解，而且要先在 GUI 選一條線才能跑。

### 電源網路第 3 段：core power pad 接到 ring（2026-12-23 23:48–23:59）

設定和 `pns.tcl` 相同，6 顆 pad 名稱用變數 `$cp` 代替。`plan.pgroute.treat_pad_as_macro` 設為 true。

| 檢查 | 結果 |
|---|---|
| 第一組 `compile_pg`（`iopg_v`、`iopg_h`） | 282 條 M2 線、28210 個 via |
| 第二組 `compile_pg`（`iopg_v2`、`iopg_h2`） | 282 條 M3 線、0 個 via |
| 每顆 pad 的線數 | 6 顆都一樣：M2 和 M3 各有 VDD 23、VSS 24 |
| `check_pg_drc`，上下兩邊 | `No errors found` |
| `check_pg_missing_vias` | 0 |
| `check_pg_connectivity` | VDD、VSS 浮接的線和 via 都是 0 |
| 存檔 | `CHIP.design`、`before_create_straps.design` |

- PGR-599 警告（接不上 pad 腳）每組 282 個：每支腳試兩種樣式，一種接上、另一種接不上，不影響連接。
- 第二組 0 個 via：14190 個候選 via 都被 DRC 擋掉。M3 線沒有浮接，推測是靠第一組從 M2 穿過 M3 的 via 接到 ring。
- `check_pg_connectivity` 顯示 737433 個標準元件和 160 顆 SRAM 浮接，因為 strap 和 rail 還沒畫，第 5 段之後要再檢查。
- 存檔後 GUI 標題顯示 `before_create_straps`，但 `current_block` 仍是 `CHIP:CHIP.design`。

### 電源網路第 4 段：strap（2026-12-24 00:03–00:50，已修正）

設定和 `pns.tcl` 相同：M5–M8，線寬 1、間距 1、pitch 8.064。`compile_pg` 跑 485 秒，6068 條線、945766 個 via。已存在 `CHIP.design`；要退回就用 `before_create_straps.design`。

| 檢查 | 結果 |
|---|---|
| VDD、VSS 浮接的線和 via | 0 |
| SRAM 的 VSS、VDDM | 都有接到 |
| SRAM 的 VDD | **53 顆沒接到**（2703 支腳 = 53 × 51） |
| `check_pg_drc -ignore_std_cells` | 67834，比基準 66560 多 1274 |
| `check_pg_missing_vias` | 72 |

**VDD 沒接到的原因：** SRAM 的 VDD 腳是 5.132 µm 寬的 M4 短腳，每顆只有一排；VDD strap 每 8.064 µm 一條，有些位置剛好沒經過。算過所有 VDD 腳的位置，整組 strap 平移也無法全部碰到，只能補線。

建議補線位置（左邊 VDD strap 中心 + 4.032，寬 1，M5 和 M7）：

| VDD 腳的 x 範圍 | SRAM 數 | 現況 | 補線中心 x |
|---|---|---|---|
| 407.687–412.819 | 10 | 沒接到 | 409.240 |
| 559.109–564.241 | 5 | 沒接到 | 562.456 |
| 785.837–790.969 | 6 | 沒接到 | 788.248 |
| 811.209–816.341 | 6 | 沒接到 | 812.440 |
| 937.259–942.391 | 3 | 只碰到邊緣 | 941.464 |
| 1002.917–1008.049 | 3 | 沒接到 | 1005.976 |
| 1028.289–1033.421 | 3 | 沒接到 | 1030.168 |
| 1255.017–1260.149 | 8 | 只碰到邊緣 | 1255.960 |
| 1381.067–1386.199 | 10 | 沒接到 | 1384.984 |
| 1406.439–1411.571 | 10 | 沒接到 | 1409.176 |

**1274 個新 DRC 錯誤：**

- 696 個（M6 包覆不足 648、VIA4 和 VIA5 切孔不足各 24）：strap 只壓到 SRAM 腳的邊緣，重疊 0.18–0.81 µm，via 放不完整。72 個缺 via 抽看 3 個也在同一處（x≈1532）。
- 578 個（M5 包覆不足）：都在 x≈549.9、y 1600–1734，也就是上方 ring 區域。`core_power1` 有一條連線的 via 比 M5 strap 邊緣多凸出 0.016 µm。

**修正（00:33–00:50）：**

1. 照上表補 10 條 VDD strap，M5 和 M7 都畫，寬 1，只畫在 core 範圍內，標籤 `vddfix`：
   `create_pg_strap -layer M5 -direction vertical -width 1.000 -net VDD -start $x -stop $x -extend_low core -extend_high core -tag vddfix`（M7 相同）
2. 刪掉違規的 478 個小 via（VIA4 173、VIA5 173、VIA6 132）和 601 塊 M5、M6 碎金屬。`core_power1` 那條線只刪 VIA4、VIA5，仍由 VIA2、VIA3 接到 M4 ring。

| 檢查 | 修正前 | 修正後 |
|---|---|---|
| VDD 沒接到的 SRAM | 53 | 0 |
| 浮接的線和 via | 0 | 0 |
| `check_pg_drc -ignore_std_cells` | 67834 | 66560（等於基準） |
| 缺 via | 72（VSS） | 24（VDD） |

剩下的 24 個缺 via 在新 strap 和 M6 的邊緣重疊處（y≈977.2、1325.0），重疊只有約 0.01–0.06 µm，放不下 via，不影響供電。

**注意：** 修正是手動做的，server 的 `pns.tcl` 還是舊的。重跑 `pns.tcl` 或移動 SRAM 後，補線位置要重算。

分析用的檔案在 server 的 `04_APR`：`pg_*.rpt`、`s.txt`、`p.txt`，可以刪除。

### 電源網路第 5 段：標準元件 rail（2026-12-24 00:50–01:52）

還原點：`before_create_rails.design`（畫 rail 前）。完成後存成 `CHIP.design` 和 `pns.design`。

**畫 rail 的指令：**

```tcl
set macros [get_cell -hier -filter "is_hard_macro"]
create_pg_std_cell_conn_pattern rail_pattern -layers {M1 M2}
set_pg_strategy power_rails -core -pattern {{name : rail_pattern}{nets : {VSS VDD}}} -blockage {macros_with_keepout : $macros} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
save_block -as CHIP:before_create_rails.design
set_pg_strategy_via_rule via_rule_1_5 -via_rule {{{{existing : ring}{nets : {VDD VSS}}{layers : {M1 M2 M3 M4 M5 M6 M7 M8}}}{via_master : default}}{{{existing : strap}{nets : {VDD VSS}}{layers : {M1 M2 M3 M4 M5}}}{via_master : default}}}
compile_pg -strategies power_rails -via_rule via_rule_1_5
```

`compile_pg` 跑 671 秒，66454 條線、1241696 個 via。有 319192 個 via 因 DRC 沒放；每段 rail 都仍有接點，14 µm 的短 rail 平均 1.76 個，和 strap 間距算出的 1.74 相符。

**清掉的 DRC 錯誤（共 1940 個，都在 SRAM 旁的 rail 端點）：**

| x 位置 | 錯誤 | 刪掉的東西 |
|---|---|---|
| 604.96、1137.17（rail 左端） | M2 最小邊長 970 | 凸出 rail 端點的 VIA1 970 個 |
| 555.99、1088.19（rail 右端） | M2 間距 970 | 單孔 VIA1 970 個、M2 小金屬 2910 塊 |

挑選方式：開啟 `DRC_report_by_check_pg_drc`，用每個錯誤的 `bbox` 找物件。

```tcl
set de [get_drc_errors -error_data DRC_report_by_check_pg_drc -filter "error_info!~*Preferred-Fat*"]
# 對每個錯誤：get_objects_by_location -classes {via shape} -intersect <bbox>
# 只收寬 < 0.25、高 < 0.1 的 VIA1 和 M2，核對數量後 remove_vias、remove_shapes
```

注意：`-intersect` 只抓跨過邊界的物件，`-touching` 只抓完全在框內的，要兩個都查才完整。

**檢查結果：**

| 檢查 | 結果 |
|---|---|
| 浮接的線、via、SRAM | VDD 和 VSS 都是 0 |
| `check_pg_drc -ignore_std_cells` | 66560（等於基準） |
| 缺 via（刪 VIA1 之前查的） | VDD 24（上一段留下的），VSS 0 |
| 沒接到電的標準元件 | 354738，全部是還沒 legalize 的；固定的元件 0。03 之後重查 |

### IR drop 分析（2026-12-24 01:41–01:49）

**更正：** 這次和下面加 M9/M10 後的數字都是在 −40 °C 算的（功耗報告的 `Temperature: -40.00`），偏樂觀。125 °C 的結果見「用新 netlist 重跑」。

```tcl
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8
```

| 電源 | 最大壓降 | 佔 0.8 V | 位置 |
|---|---|---|---|
| VDD | 81.486 mV | 10.2% | (732.742, 963.072) M1 |
| VSS | 78.557 mV | 9.8% | (732.100, 975.168) M1 |

- 兩個最差點幾乎同一處，合計約 160 mV（20%）。
- 分析用的核心電流約 204 mA（163 mW）。總功耗 683 mW 中有 520 mW 算在 IO pad 上，沒有算進核心。
- 沒有實際的 switching activity：register 只有 0.1 mW、組合邏輯 11 mW，所以真實工作時的壓降可能更大。
- VDD 從 pad 到 ring 就掉了約 16 mV 以上，其餘掉在 ring 到晶片中央。
- M9–M11 目前完全沒有電源線。
- `core_power6` 的 VDD 有 19 條線在 core 左邊界外，分析沒有算進去（只算 4 條）。抽查 3 條，都有接到 ring，所以 VDD 的結果略為悲觀。

### 加 M9、M10 電源線（2026-12-24 01:58–02:18）

還原點：`pns.design`（加之前）。完成後存成 `CHIP.design` 和 `pns_m9m10.design`。server 和本機的 `pns.tcl` 都還沒有這段。

```tcl
create_pg_mesh_pattern mesh_pattern_9_10 -layers {{{vertical_layer : M9} {width : 2} {spacing : 2} {pitch : 8.064} {trim : true}} {{horizontal_layer : M10} {width : 2} {spacing : 2} {pitch : 8.064} {trim : true}}}
set_pg_strategy Strategy_9_10 -core -pattern {{name : mesh_pattern_9_10}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
set_pg_strategy_via_rule via_rule_9_10 -via_rule {{{{existing : ring}{nets : {VDD VSS}}{layers : {M8}}}{via_master : default}}{{{existing : strap}{nets : {VDD VSS}}{layers : {M8}}}{via_master : default}}}
compile_pg -strategies Strategy_9_10 -via_rule via_rule_9_10
```

M9、M10 各 334 條，123079 個 via。沒有浮接，DRC 66560（等於基準），缺 via 仍是 VDD 24、VSS 0。

| 項目 | 加之前 | 加之後 |
|---|---|---|
| VDD 最大壓降 | 81.486 mV | 41.276 mV（5.2%） |
| VSS 最大壓降 | 78.557 mV | 38.616 mV（4.8%） |
| M9 被電源佔用（含間距） | 0% | 73.2% |
| M10 被電源佔用（含間距） | 0% | 89.2% |

- 兩次的功耗條件相同（約 204 mA，沒有實際的 switching activity），CTS 後要重跑。
- 加之後，VDD 從 pad 到 ring 就掉了約 16.5 mV 以上，佔總壓降約四成。要再降，應補強 pad 到 ring 的連線或增加電源 pad。
- 壓降圖：`screenshots/ir_drop_vdd_before_m9m10.jpg`、`screenshots/ir_drop_vdd_after_m9m10.jpg`（兩張的顏色刻度不同，紅色分別從 73.3 和 37.1 mV 開始）。

### 電源網路後重跑擺放（2026-12-24 02:21 開始）

```tcl
create_placement -incremental; save_block; report_congestion -rerun_global_router
```

- `create_placement -incremental`：完成，log 沒有 Error。
- OPT-069（SRAM 的 `WTSEL[0]`、`RTSEL[0]` 沒接 tie cell）這次沒有再出現。
- `report_congestion`：單一 thread，比電源網路之前慢很多，GR phase 1 跑到 90% 就花了 58 分鐘。03 起改用 8 個 thread。

**壅塞變嚴重，原因是 cell 太集中：**

- GR phase 1：overflow 979,007、溢出 GRC 4.58%。電源網路之前同一階段是 9,168、0.04%，但那次是在 `create_placement -floorplan` 之後量的，還沒跑過增量擺放。
- 標準元件只佔 core 的 10%，但增量擺放自動選 `max_density 0.60`，把 cell 擠在中央約 560×380 µm。M5–M10 又被電源線佔掉一部分，所以繞不過去。
- 03:58 按一次 Ctrl+C 中斷 congestion（03:51 進入 phase 2，結論已經明確）。擺放在 02:33 已存檔。

在 `q/` 另開一個 ICC2，唯讀開啟 `CHIP.design` 做試驗（不存檔）：

```tcl
open_lib -read ../CHIP
open_block -read CHIP:CHIP.design
set_host_options -max_cores 8
set_app_options -name place.coarse.max_density -value 0.35
create_placement -incremental
report_congestion -rerun_global_router
```

| max_density | overflow | 溢出 GRC | 線長（Initial） |
|---|---|---|---|
| 自動（0.60） | 722,734（phase 3） | 662,386（3.32%） | 16,645,302 |
| 0.35 | 114,327（log 的 phase 3 是 94,023） | 84,261（0.42%） | 21,137,012（+27%） |
| 0.45 | 218,248 | 183,353（0.92%） | 約 19,043,000（phase 1） |

- 0.35 剩下的壅塞主要在 M2（49,181）和 M3（13,808），M4 以上很少。有 cell 疊在同一點，例如 (1150, 602) 旁 2×2 µm 有 210 顆，因為還沒 legalize。
- 8 個 thread 跑完整個 global route 約 15 分半。

決定用 0.35：後面還會加 buffer，先確保繞得過去；timing 需要時再往 0.40 調。

**改在副本上繼續（2026-12-24 05:05）：** 主 ICC2 按了 Ctrl+C 後一小時以上沒有回到提示字元。沒有強制關閉（後來在 06:07 自己停好，`CHIP` 仍開著、可以用），改用 `copy_lib` 複製一份，原本的 `CHIP` library 不動：

```tcl
copy_lib -from_lib ../CHIP -to_lib CHIP_N
open_block CHIP_N:CHIP.design
link_block
```

副本位置：server 的 `04_APR/q/CHIP_N`。log 在 `04_APR/q/icc2_output.txt`。

### 重要：合成的 1 GHz 是用快 corner 算的（2026-12-24 05:03）

不計線延遲（`time.delay_calculation_style zero_interconnect`）的 setup slack：

| 終點 | 慢 corner（`Mfunc:max`） | 快 corner（`Mfunc:min`，試驗時暫時開 setup） |
|---|---|---|
| FF 的 D 腳 | -0.62 ns | -0.05 ns |
| SRAM 輸入 | -0.65 ns | -0.14 ns |

- 合成的 `setup_timing.rpt` 顯示 wire load library 是 `N16ADFP_StdCellff0p88v125c_ccs`，且是 ZeroWireload。
- server 的 `02_SYN/.synopsys_dc.setup` 裡，`target_library` 第一個就是 `ff0p88v125c`。DC 對同名 cell 用了它，所以 `set_operating_conditions -max ss0p72vm40c` 沒有讓延遲變成慢 corner。
- 全部路徑的 WNS 是 -6.42 ns，最差的都是還沒加 buffer 的 reset（`CDN`），等 `place_opt` 處理。
- **影響：** 現在這份 netlist 在慢 corner 很難跑到 1 GHz。根本解法是用 ss library 重新合成，之後 01 起要重跑。待使用者決定。

**試驗合成（2026-12-24 05:09–06:39）：** 在 server 的 `02_SS/` 用同一份 `syn16.tcl` 跑，只改 `.synopsys_dc.setup`：`target_library` 只留 ss 0.72 V 125°C 的 std cell、IO、SRAM，ss m40c 和 ff 125c 的 std cell library 移到 `link_library`。原本的 `02_SYN` 沒有改。

| 慢 corner、連線延遲算 0 的最差 setup slack | 現在的 netlist（ICC2 量） | ss 試驗合成（DC 量） |
|---|---|---|
| FF | −0.62 ns | −0.08 ns |
| SRAM 輸入 | −0.65 ns | −0.17 ns（Unified Buffer 的 `D`） |
| 輸出 pad | 沒有單獨量 | −0.18 ns（`host_data_o`） |
| cell 總面積 | 956,330 | 960,014 |

- 違規終點還有 10,157 個，其中 FF 5,706、SRAM 4,191。
- 結論：用 ss library 重新合成有明顯改善，但還沒算連線延遲就差 0.18 ns，所以慢 corner 的 1 GHz 仍然到不了，還要放慢 clock 或改 RTL。
- 兩欄由不同工具量，只能看大概差距。
- `syn16.tcl` 的操作條件是 ss m40c（setup）和 ff 125c（hold），和 ICC2 的 ss 125c、ff m40c 不同；正式重跑前要一起對齊。
- 輸出在 `02_SS/Netlist`、`02_SS/Report`；`02_SS/s.txt` 是我存的 setup 違規清單，可以刪。

### 02 完成（副本 `CHIP_N`，2026-12-24 05:13）

```tcl
set_host_options -max_cores 8
set_app_options -name place.coarse.max_density -value 0.35
create_placement -incremental; save_block; save_block -as CHIP_N:design_planning.design; save_lib
```

擺放約 6 分鐘，沒有錯誤。

### 03 placement（副本 `CHIP_N`，2026-12-24 05:13 開始）

```tcl
source ../script/tcl/add_tie.tcl
set_app_options -name place.legalize.enable_advanced_legalizer -value false
set_app_options -name place.legalize.enable_advanced_prerouted_net_check -value false
place_opt; save_block -as CHIP_N:place_opt.design
```

03 腳本開頭的 `report_congestion` 跳過，因為相同設定（0.35）剛量過。

**`place_opt` 結果（05:13–08:33，3 小時 19 分，存成 `CHIP_N:place_opt.design`）：**

| | 之前 | `place_opt` 後 |
|---|---|---|
| Setup WNS / TNS / 違規數 | −6.42 / −109,439 / 132,890 | −0.468 / −428.3 / 3,885 |
| 其中 FF 之間（`clk`） | — | −0.291 / −415.5 / 3,595 |
| 其中輸出（reg2out） | — | −0.468，8 個 |
| 其中輸入（in2reg） | — | −0.154，282 個 |
| Hold WNS / 違規數 | −0.08 / 7,469 | −0.095 / 1,732（留給 CTS） |
| max transition / max cap 違規 | — | 13 / 50 |
| 總線長 | 21.1M | 13.7M |

- Reset（`async_default`）沒有違規了。
- Clock 還是 ideal，這些數字用的是估計的 clock latency，CTS 後才準。
- 訊息 MV-223（bump cell `default_bump_array_0_1_0` 沒有相關電源腳）出現多次，不影響擺放，clock 平衡會跳過這個點。

**`refine_placement` + `legalize_placement`（腳本的下一步）沒有採用：**

| | `place_opt` | 再跑 refine + legalize |
|---|---|---|
| Setup WNS / TNS / 違規數 | −0.47 / −428 / 3,885 | −0.54 / −537 / 8,150 |
| Hold WNS / 違規數 | −0.09 / 1,732 | −0.09 / 2,064 |
| 擁塞的 GRC | 0.18%（phase 1） | 0.18%（phase 3，overflow 39,714） |
| 總線長 | 13.70M | 13.22M |

擁塞沒有改善，timing 變差，所以往下用 `place_opt` 的結果。refine 版在 `CHIP_N` 的 `CHIP.design` 和 `refined.design`。

```tcl
open_block -edit CHIP_N:place_opt.design; link_block
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST; set_voltage 1.98 -corners min -object_list VDDPST
check_legality; check_pg_connectivity; check_pg_drc
save_block; save_block -as CHIP_N:placement.design; save_lib
```

| 檢查（`placement.design`） | 結果 |
|---|---|
| `check_legality` | 通過 |
| `connect_pg_net` | VDD 792,381、VSS 792,221、VDDPST 1,416 根，VDDPST 沒有接到 VDD |
| `check_pg_connectivity` | 浮接的線、via、標準元件、SRAM 都是 0（之前有 354,738 個標準元件沒接到） |
| `check_pg_drc` M4 間距 | 66,560，等於基準（SRAM 內部） |
| `check_pg_drc` M2 間距 | **234,863，待處理** |

- **M2 間距：** M2 rail 寬 0.09 µm，和元件內部 M2 的間距 0.067，規則要 0.081（寬金屬間距）。抽樣約四分之三在 FF（`DFCNQ`），其他在 FA、XOR 等元件。要用 ICV 確認是不是真的違規；是的話要把 M2 rail 改細或不畫 M2 rail，之後重跑 IR drop。
- **輸出 pad 路徑（−0.47 ns）：** pad 自己 0.52 ns，加 `output_delay` 0.40 ns 是 0.92 ns，超過可用的 0.90 ns（週期 1.0 扣 uncertainty 0.1）。1 GHz 下怎麼擺都不會過，要改 IO 規格、放慢 clock，或在 pad 前加輸出 FF。

報告在 server 的 `04_APR/q/`：`pt.rpt`（最差 300 條）、`po.rpt`（輸出路徑）、`c.rpt`、`d.rpt`、`l.rpt`。

### 04 CTS（副本 `CHIP_N`，2026-12-24 09:12 開始）

工作用的 block 是 `CHIP_N:cts_wk.design`，從 `placement.design` 複製，不動 03 的存檔。

```tcl
copy_block -from CHIP_N:placement.design -to CHIP_N:cts_wk.design
close_blocks -force; open_block -edit CHIP_N:cts_wk.design; link_block
report_clocks -skew; check_design -checks pre_clock_tree_stage
check_clock_trees > ck.rpt; check_mv_design > mv.rpt; check_timing > tk.rpt
source ../script/tcl/cts_setup.tcl
source ../script/tcl/cts_app_options.tcl
remove_ideal_network -all
clock_opt -to build_clock; report_clock_qor
save_block; save_block -as CHIP_N:cts_bld.design
clock_opt -from route_clock -to final_opto
```

腳本是一次跑完 `clock_opt`，這裡拆成兩段，內容相同，中間可以先檢查。

**CTS 前檢查：**

- MV-050 有 16,960 個錯誤（160 顆 SRAM × 106 支腳），CTS-901 有 3 條 clock net。原因是 SRAM 訊號腳對應的電源是 macro 內部的 `VDD_i`，外面沒有這條 net。確認過 `place_opt` 有在 SRAM 輸入前加 buffer，不影響最佳化。
- TCK-001 有 1,668 個沒有約束的終點，看過的都是接固定值的 SRAM 腳，正常。
- 沒有 scan chain，沒有設 clock NDR。

**`build_clock` 結果（09:19–10:16）：**

| | 慢 corner | 快 corner |
|---|---|---|
| Clock 終點 | 63,813 | 63,813 |
| 級數 / buffer 數 | 32 / 1,853 | 32 / 1,853 |
| 最大延遲 | 0.99 ns | 0.90 ns |
| Global skew | 0.51 ns | 0.40 ns |
| Transition 違規 | 2 | 3 |

Global skew 大，主要是 `clock_opt.flow.enable_ccd` 開著，工具刻意用 skew 補 setup。

**`clock_opt` 到 `final_opto` 結果（10:19–12:19）：**

| 路徑 | 最差 slack | TNS | 違規數 |
|---|---|---|---|
| Setup：內部（`clk`） | −0.17 | −18.81 | 693 |
| Setup：輸入到 FF | −0.56 | −42.83 | 162 |
| Setup：FF 到輸出 | −0.69 | −4.89 | 8 |
| Hold | −0.013 | −0.04 | 25 |

| Clock tree | 慢 corner | 快 corner |
|---|---|---|
| 級數 / buffer 數 | 45 / 1,991 | 45 / 1,991 |
| 最大延遲 | 1.15 ns | 1.00 ns |
| Global skew | 0.57 ns | 0.47 ns |
| Transition 違規 | 0 | 5 |

最大的 local skew 是 0.43 ns（`r_data_reg_207_` 到 `output_buffer_reg_207_`）。整體還有 max transition 22 個、max capacitance 61 個。

**`synthesize_clock_trees -postroute`（腳本的下一步）沒有採用：**

| | `clock_opt` 後 | 再跑 post-route CTS |
|---|---|---|
| Setup WNS / TNS / 違規數 | −0.69 / −66.5 / 863 | −0.69 / −69.8 / 1,085 |
| Hold WNS / TNS / 違規數 | −0.01 / −0.04 / 25 | −0.05 / −0.96 / 63 |

Setup 和 hold 都變差，所以 `cts.design` 用 `clock_opt` 的結果。post-route 版留在 `cts_pr.design`。

```tcl
save_block -as CHIP_N:cts_opt.design; report_qor > q1.rpt
synthesize_clock_trees -postroute; report_qor > q2.rpt
save_block -as CHIP_N:cts_pr.design
close_blocks -force; open_block -edit CHIP_N:cts_opt.design; link_block
report_clock_qor; report_clock_timing -type skew
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST; set_voltage 1.98 -corners min -object_list VDDPST
check_legality; check_pg_connectivity
save_block; save_block -as CHIP_N:cts.design; save_lib
check_pg_drc
```

| 檢查 | 結果 |
|---|---|
| `check_legality` | 通過 |
| `connect_pg_net` | VDD 785,218、VSS 785,058、VDDPST 1,416 根 |
| `check_pg_connectivity` | 畫面上看到的浮接數都是 0，完整報告在 `c2.rpt` |
| `check_pg_drc` | M4 66,560（基準）、M2 234,431（跟 03 同一個問題，待處理） |

**IO 約束不適合包了 pad 的 CHIP（待決定）：**

- 輸入用 `set_driving_cell DFQD1` 去推 pad。pad 那條 net 有 0.61 pF，這顆小 FF 就多了 0.72 ns，transition 1.25 ns。實際推 pin 腳的是外部晶片的輸出 pad。
- 輸出負載設約 0.001 pF（一根 FF 的 D 腳），比實際板子小很多，所以輸出 pad 的 0.53 ns 是偏樂觀的。
- 這些設定在 `syn16.tcl:102-104`，適合沒有 pad 的 block。

報告在 `q/`：`q1.rpt`、`q2.rpt`、`pi.rpt`、`pi2.rpt`（輸入）、`po2.rpt`（輸出）、`pr.rpt`（內部）、`ph.rpt`（hold）、`l2.rpt`、`c2.rpt`、`d2.rpt`。截圖：`screenshots/cts_*.jpg`。

**其他紀錄：**

- 08:16 左右遠端桌面斷線，重連後工作都還在。
- 試跑的 ss 合成（`02_SS`）最後一個 `report_timing` 卡住，確認是自己開的 DC 後把它關掉，輸出檔都完整。
- Server 上可刪的東西：`02_SYN/sdf_test/`（約 900 MB）、`02_SYN/e.sed`、`04_APR` 的 `pg_*.rpt`、`s.txt`、`p.txt`、`pg_routing_errors.txt`、`02_SS/s.txt`。

### 1 GHz 的改法（2026-12-24，使用者決定 clock 維持 1 ns）

- IO 約束：輸入的 `set_driving_cell` 換成 `set_input_transition`，輸出負載改用板子的值（數值待定）。
- 內部：`STORE_C` 在一個 cycle 內做完 `acc_mem` 32 選 1、29×18 乘法、右移、飽和、寫進 Unified Buffer。`OP.sv` 是純組合邏輯，要切 pipeline，`TSC.sv` 的寫入位址和 valid 要一起延後。
- 輸出：`host_data_o` 是 `output_buffer` 32 選 1 後直接接 pad。改成移位暫存器，讓 FF 直接推 pad，介面的 cycle 數不變。
- 輸出就算由 FF 直推：clk-to-Q 0.08 + pad 0.53 + uncertainty 0.10 = 0.71 ns，所以 output delay 最多 0.29 ns（現在是 0.40）。
- 合成改用 ss library，操作條件和 ICC2 對齊，然後 APR 從 01 重跑。

**RTL 第一輪修改（2026-12-24 12:50，本機和 server 的 `01_RTL` 都改好，md5 一致）：**

| 檔案 | 修改 |
|---|---|
| `OP.sv` | 加兩級暫存器：讀出加 ReLU、乘法；右移和飽和放在第三級 |
| `TSC.sv` | 每列等 2 個 cycle 才輸出；UB 寫入延後 1 個 cycle；`busy` 改由 FF 輸出 |
| `TPU.sv` | UB 寫入資料改從 `r_data` 來，不再直接接乘法結果 |
| `TPU_IO_BRIDGE.sv` | `output_buffer` 改成移位暫存器，`host_data_o` 由 FF 直接推 pad |

- Server 改之前的版本備份在 `tpu/rtl_bak/`，`1` 到 `4` 是我打的修改內容。
- Server 上其他 RTL 檔是較舊的 commit，和本機只差排版、註解和區塊名稱，功能相同。`TSC.sv` 的宣告順序和 VCS coverage 註解以 server 為準，已帶回本機。
- RTL 模擬（server VCS，`01_run`）：28 / 28 通過，163,339 個 cycle（原本 163,201，多 0.08%）。log 在 `01_RTL/rtl_new.log`。

**改 RTL 前的 ss 試合成違規分類（`02_SS/r0/s.txt`，連線延遲算 0）：**

| 終點 | 最差 slack | 數量 | 處理 |
|---|---|---|---|
| `host_data_o` | −0.18 | 4 | 第一輪已改 |
| UB SRAM 的 `D` | −0.17 | 約 4,068 | 第一輪已改 |
| `r_data` | −0.08 | 96 | 第一輪已改 |
| PE 的 `psum_o` | −0.06 | 1,513 | 看新的試合成結果 |
| `acc_mem` | −0.06 | 3,839 | 看新的試合成結果 |
| `input_buffer` | −0.05 | 256 | 改 IO 約束 |
| SRAM 的 `BWEB` | −0.02 | 372 | 看新的試合成結果 |

新的試合成（12:59 開始）在 `02_SS`，用 `02_run`。`syn16.tcl` 多了三行：輸出和輸入各自一個 path group，加上 `set_critical_range 0.1`。上次的結果移到 `02_SS/r0/`。`02_SYN` 沒有動。

**IO 約束試驗（2026-12-24 13:08，在 `cts_opt.design` 上量，沒有存檔）：**

| `host_data_o` 的負載 | pad 延遲（慢 corner） | pad 輸出 transition |
|---|---|---|
| 0.001 pF（原本） | 0.53 ns | 0.04 ns |
| 1 pF | 0.55 ns | 0.07 ns |
| 2 pF | 0.57 ns | 0.09 ns |
| 5 pF | 0.67 ns | 0.30 ns |
| 10 pF | 0.79 ns | 0.54 ns |

- 輸入拿掉 `set_driving_cell`，改成 `set_input_transition 0.2`：所有輸入路徑的最差 setup slack 從 −0.56 變成 +0.12 ns。
- 課程沒有規定 IO 數值。建議值：input transition 資料 0.2 / clock 0.1 ns、input delay 0.4 ns、output delay 0.2 ns、輸出負載 2 pF，並拿掉 `set_max_capacitance 0.1 [all_inputs]`。待使用者確認。
- 由 FF 直推 pad 時的估算：0.08 + 0.57 + 0.10 + 0.20 = 0.95 ns，剩 0.05 ns，還沒算 FF 到 pad 的繞線。
- `02_SS/.synopsys_dc.setup` 刪掉第 43 行 `set_case_analysis_with_logic_constants true`（打錯字，每次都執行失敗）。

**加 `IO_REG`（2026-12-24 13:31，本機和 server 都改好）：**

使用者決定輸出負載 1 pF、output delay 維持 0.4 ns，所以輸入和輸出要各用自己的 FF，clock 才能分開調。

| 檔案 | 修改 |
|---|---|
| `01_RTL/IO_REG.sv` | 新增，放在 pad 和 `TOP` 中間。輸入先進 FF，再進 4 格 FIFO；輸出、`busy`、`done` 由 FF 直接推 pad |
| `01_RTL/CHIP.v` | 接上 `u_IO_REG`；`TOP` 改接 `core_*` |
| `01_RTL/file.f`、`02_SYN/file.f`（server 還有 `02_SS/file.f`） | 加 `IO_REG.sv` |
| `00_TESTBED/PATTERN.sv` | 照新的外部規則收資料，見下面 |

外部規則的改變：

- `host_out_ready`：某一拍是 1，代表 2 拍後收得下一筆。`host_out_valid` 是 1 的每一拍都是新的一筆，拉低 ready 後最多還會來 2 筆。
- `done`：送完指令後，上一個指令的 `done` 還會多停幾拍，host 要先等它變 0，再等它變 1。
- `host_valid` / `host_ready` 的規則不變。

testbench 的檢查：舊的「暫停時資料不能變」已經不適用，換成兩個 assertion：沒給 ready 不能送資料、不能多送。

RTL 模擬（server VCS，`01_run`）：28 / 28 通過，編譯沒有警告，164,215 個 cycle（加之前 163,339，多 0.54%）。log 在 `01_RTL/rtl_io.log`，舊檔備份在 `rtl_bak/`。

12:59 開始的試合成讀的是加 `IO_REG` 之前的 RTL，只用來看 `ACC` 和 PE 的 timing。`IO_REG` 的 timing 還沒合成過。

**第一輪 RTL 的試合成結果（12:59 到 14:29，結果在 `02_SS/r1/`，連線延遲算 0，ss 0.72 V 125 °C）：**

| path group | 原本的 IO 約束 | 換成新的 IO 約束（同一份 netlist，只重算） |
|---|---|---|
| `clk`（內部） | 0.00，0 個違規 | 0.00，0 個違規 |
| `IN` | 0.00，0 個違規 | +0.13，0 個違規 |
| `OUT` | −0.10，8 個違規 | −0.14，8 個違規 |
| max transition | 13 個違規 | 0 |

- 改 RTL 前內部有約 1 萬個違規，現在是 0，所以 `ACC` 和 PE 不用再加 pipeline。
- PE 最差路徑幾乎都是 D1、非 LVT 的 cell，整顆 LVT 約 8,000 顆（約 2%），還有加速空間。
- `OUT` 的 −0.14 要在 CTS 讓輸出 FF 的 clock 早到來補。
- Hold 有 6,112 個違規（最差 −0.07），是理想 clock 下的數字，留給 CTS 後修。

**第二次合成（14:55 開始，在 `02_SS`，用 `02_run`）：** RTL 含 `IO_REG`。`syn16.tcl` 的修改（`s.sed`）：

- setup uncertainty 合成時用 0.2，替繞線多留 0.1 ns；合成完改回 0.1 再出報告和 SDC。
- max operating condition 改成 `ss0p72v125c`，和 ICC2 的 setup corner 一致。min 維持 `ff0p88v125c`，因為 `ff0p88vm40c` 的標準 cell 沒有載入，hold 由 APR 修。
- 輸入拿掉 `set_driving_cell`，改成 `set_input_transition`（資料 0.2、clock 0.1）；輸出 `set_load 1`；拿掉 `set_max_capacitance 0.1`。input / output delay 都是 0.4。
- 多輸出 `Report/qor.rpt`。

本機 `src/02_SYN/syn16.tcl` 已同步上面的約束，也補上 server 版原本就有的 path group、critical range，以及「先寫 SDC、再設 `ipad_clk/C` ideal、最後寫 SDF」的順序。本機版 `compile_ultra` 之後用的仍是 `compile -only_hold_time`，server 版是 `compile_ultra -incremental`，這個差異還在。

**第二次合成的結果（16:19 完成，setup uncertainty 0.1，ss 0.72 V 125 °C，連線延遲算 0）：**

| path group | 最差 slack | TNS | 違規數 |
|---|---|---|---|
| `clk`（內部） | +0.10 | 0 | 0 |
| `IN` | +0.32 | 0 | 0 |
| `OUT` | −0.14 | −1.07 | 8 |
| hold | −0.06 | −217.46 | 6,624 |

- max transition、max capacitance 都是 0 個違規；cell 面積 977,699（第一次 965,916，多 1.2%）。
- `OUT` 留給 CTS 用輸出 FF 的早 clock 補，hold 留給 CTS 後修。
- 資料夾已更換：舊的 `02_SYN` 改名成 `02_SYN_old`，`02_SS` 改名成 `02_SYN`（裡面的 `r0/`、`r1/` 是前兩次試合成的結果）。

**Gate sim（16:57–17:39，`03_run`，記錄在 `03_GATE/gate_io.log`）：** 28/28 通過，164,215 個 cycle，0 個 timing violation。testbench 的 clock 週期是 10 ns，所以驗的是功能和 hold，不是 1 GHz 的 setup。

### 用新 netlist 重跑（`CHIP_R2`，2026-12-24 17:40 開始）

輸入：`CHIP.v` 是第二次合成的 `CHIP_syn.v`；`mcmm/CHIP.sdc` 用 `sed -e 9,12d -e /ideal_net/d` 從 `CHIP_syn.sdc` 產生。舊檔改名成 `.old`。

指令已整理進本機的 `script/`（`common.tcl`、`01_design_setup.tcl`、`02_design_planning.tcl`、`tcl/pns.tcl`、`tcl/pg_fix.tcl`、`tcl/place_macros.tcl`）。在 server 上是逐條執行，整理後的腳本還沒有整支跑過。

| 步驟 | 結果 |
|---|---|
| 01 design setup | 427,198 個 instance，兩個 corner 的溫度都沒有不符 |
| Floorplan | 直接指定 core 尺寸，die 1819.258 × 1819.008，和上次相同 |
| IO | `check_io_placement` 沒有違規，1,612 個 IO cell 位置和上次相同 |
| SRAM | 沿用上次的 160 個位置（`tcl/macro_place.txt`），`check_finfet_grid` 沒有違規 |
| Boundary / tap cell | 269,424 / 41,319 |
| VDDPST | 1,416 根，接電源腳並設電壓後 PVT 沒有不符 |
| M5–M8 strap、10 條補的 VDD 線 | 清掉 478 個 via、601 個 shape |
| M1、M2 rail | 清掉 970 個 VIA1，再清 970 個 VIA1、2,910 個 M2 shape |
| M9、M10 | 668 條線、123,079 個 via |
| 電源檢查 | 浮接 0；缺 via 為 VDD 24、VSS 0；DRC 66,560（基準值，都在 SRAM 內部） |
| 擺放（密度上限 0.35） | 7 分 47 秒，18:55 完成 |
| IR drop（125 °C） | 只靠 6 個電源 pad：VDD 89.9 mV、VSS 83.3 mV；加上中央 bump（理想值）：4.3 / 3.4 mV |
| 03 `place_opt` | 19:43–22:37（2 小時 55 分），存成 `placement.design`，結果見下面 |
| 04 CTS 第一版 | 00:00–02:39，存成 `cts_bld.design`、`cts_opt.design`，結果見下面 |
| 04 CTS 第二版 | 03:30–05:50，工作 block 是 `ct2`，存成 `cts2_bld.design`、`cts2_opt.design`；檢查通過，存成 `cts.design`（採用這版） |
| M2 rail 修正 | 12-25 13:35–13:41，存成 `cts_m2.design` |
| M11 和 bump 供電 | 12-25 13:42–13:48，存成 `cts_pg.design`，**繞線從這個 block 開始** |

**IR drop（2026-12-24 19:20–19:40，在 `design_planning` 的擺放上分析）：**

| | 上次（−40 °C） | 這次（125 °C） |
|---|---|---|
| 時脈腳功耗 | 139 mW | 175 mW |
| SRAM 功耗 | 13.4 mW（漏電 0.06） | 42.6 mW（漏電 32.4） |
| 核心電流 | 204 mA | 297 mA |
| VDD 最大壓降 | 41.3 mV | 89.9 mV（11.2%） |
| VSS 最大壓降 | 38.6 mV | 83.3 mV（10.4%） |

- 電流增加 46%，壓降變成約 2.2 倍，其餘推測是金屬電阻在高溫變大。
- 只從上下 6 個 core 電源 pad 供電不夠，CTS 後核心電流還會再增加。
- server 的 `script/tcl/add_virtual_pad.tcl` 會把 150 個沒用到的 bump 照棋盤格分給 VDD、VSS（各 75 個），bump 中心當成供電點。這樣算是 VDD 4.316 mV、VSS 3.411 mV。
- **這是理想值：** M11、AP 目前沒有任何電源線，bump 還沒有實際接到 M10；部分虛擬供電點也直接落在 M3、M5、M6。
- **待辦（05 繞線前）：** 補 M11 電源線、M10–M11 和 M11–AP 的 via，讓 bump 真的接上，再重跑 IR drop。
- 分析用的虛擬供電點和 bump 連線沒有存檔，block 已退回 `design_planning`。報告：server 的 `04_APR/ir.log`、`ir2.log`、`pw.log`。

存檔：`design_setup`、`die_init`、`before_pns`、`before_create_straps`、`before_create_rails`、`pns`、`pns_m9m10`、`design_planning`。

- 第一次執行 `place_macros.tcl` 時變數 `a` 和 session 裡的舊變數衝突，SRAM 沒有擺上去，後面的 boundary 和 tap cell 因此放錯。沒有存檔，關掉 block 從 `die_init` 時的狀態重做，腳本已加上 `unset`。
- 沒開 GUI 時 `close_drc_error_data` 會報 ERRDM-006。不關也能重跑 `check_pg_drc`，所以腳本裡拿掉了。
- 本機的 `CHIP.io` 和 `create_power_pad.tcl` 原本是 8 個 core 電源 pad 的版本，已改成和 server 相同的 6 個。

**03 擺放結果（ideal clock，ss 0.72 V 125 °C）：**

| path group | 最差 slack | TNS | 違規數 |
|---|---|---|---|
| `clk`（內部） | −0.0014 | −0.018 | 126 |
| `IN` | −0.069 | −0.14 | 8 |
| `OUT` | −0.185 | −1.41 | 8 |
| hold（`clk`） | −0.089 | −2.38 | 166 |

- `check_legality` 通過，電源網檢查沒有看到浮接，壅塞 0.40%，兩個 corner 的 PVT 都相符，max capacitance 56 條待修。
- `IN` 違規：看到的最差路徑是 `rst_n` 從 pad 直接推到內部 FF 的 recovery（一個週期內要到）。CTS 後再看，需要時要在 RTL 或約束處理。
- `OUT` 只有 8 條：`host_data_o[3:0]` 在 `TPU.sv:117-118` 固定是 0，接 tie cell，沒有 timing path。

**04 CTS 設定：**

- 上次 CTS 後，port 的參考 latency 是 0.45–0.48 ns，輸出 FF 的 clock 卻在 0.78 ns，所以 `OUT` 差到 −0.69 ns。
- 照每條輸出路徑算，輸出 FF 的 clock 要比參考早 0.17–0.27 ns。`place_opt` 的 CCD 已經給了 −0.01 到 0.08，所以用 `set_clock_balance_points -delay` 再加 0.2 ns（慢 corner）和 0.15 ns（快 corner）。正值代表 clock 早到，兩者會相加。
- 代價：輸出 FF 前一級的餘裕只有 0.00–0.11 ns，會被吃掉，要靠 CTS 的 useful skew 和最佳化補回來。

**04 CTS 第一版結果（`cts_opt`，02:39 完成）：**

| path group | 最差 slack | TNS | 違規數 |
|---|---|---|---|
| `clk`（內部） | −0.12 | −4.23 | 449 |
| `IN` | −0.07 | — | 26 |
| `OUT` | −0.17 | — | 8 |
| hold（`clk`） | −0.021 | −0.054 | 15 |

- 最大延遲 0.96 ns，global skew 0.46 ns（上次 1.15 / 0.57）。
- 內部違規的起點：Unified Buffer 136、Weight Memory 45、PE 的 `weight_o` 141；終點最多的是 PE 的 `psum_o`（217）。

**`OUT` 和 `rst_n` 互相衝突：**

- IO port 的參考 latency 正常是所有 clock 終點的中位數，這版是 0.77（early）/ 0.82（late）ns。
- `ccd.adjust_io_clock_latency` 預設是 true，CCD 把它調到 0.59 / 0.63 ns。輸出 FF 的 clock 在 0.50–0.55 ns，和參考只差 0.04，所以 `OUT` 不過。
- 用中位數算（只在記憶體裡試，沒有存檔）：`OUT` 全過（+0.01 ns），但 `rst_n` 有 62,009 個 FF 的 recovery 不過，最差 −0.26 ns；資料輸入另有 8 條。
- 輸出 FF 自己也接 `rst_n`：`OUT` 要過，clock 要比參考早約 0.21 ns；`rst_n` 要過，最多只能早約 0.26 ns 再扣掉 reset 從 pad 走到 FF 的時間（現在約 0.23 ns）。兩個條件沒有交集，調 clock 解不掉。
- 結論：`rst_n` 要在 RTL 或約束處理（待使用者決定）。建議在 `IO_REG` 加 reset synchronizer，`rst_n` 只進兩顆 FF，內部 reset 從 FF 出發。

**第二版的設定（沒有放寬任何約束）：**

```tcl
eb max 0.22; eb min 0.17   ;# 輸出 FF 提早量
group_path -name RST -from [get_ports rst_n] -weight 0.1
set_app_options -name ccd.adjust_io_clock_latency -value false
set_app_options -name ccd.skip_path_groups -value RST
set_app_options -name ccd.timing_effort -value high
```

**第二版結果（`cts2_opt`，採用）：**

| | 第一版 | 第二版 |
|---|---|---|
| `clk` setup 最差 / TNS / 違規數 | −0.12 / −4.23 / 449 | −0.06 / −1.49 / 339 |
| `IN` | −0.07 / 26 條 | +0.01 / 0 條 |
| `OUT` | −0.17 / 8 條 | −0.14 / −0.62 / 8 條 |
| `rst_n`（第一版算在 `IN` 裡） | — | −0.13 / −0.72 / 11 條 |
| Hold 最差 / TNS / 違規數 | −0.021 / −0.054 / 15 | −0.007 / −0.010 / 12 |
| Max latency / global skew（max corner） | 0.96 / 0.46 | 0.96 / 0.45 |
| Max transition / max cap 違規 | 1 / 50 | 3 / 50 |

- `rst_n` 的 11 條裡有 8 條是 `IO_REG` 的輸出 FF（−0.06 到 −0.13），另外 3 條在 −0.01 以內。輸出 FF 的 clock 為了 `OUT` 提早到 0.49 ns，`rst_n` 就來不及。
- `OUT` 最差是 `host_ready`：輸出 pad 本身 0.59 ns。輸出 FF clock 0.56 ns，IO 參考 0.63 ns，只早 0.07 ns，要再早約 0.14 ns，但那樣 `rst_n` 會更差。
- 檢查：`check_legality` 通過；浮接 0；PG DRC 是 M4 66,560（基準）+ M2 242,571（下面修掉）。

**套用到 `CHIP_R2`（2026-12-25 13:35–14:04）：**

| 步驟 | `check_pg_drc` | 浮接 |
|---|---|---|
| M2 rail 33,227 條改成 0.064 µm | M4 66,560 + M2 最小寬度 3,072、最小邊長 6,144 | — |
| 清掉端點的 VIA1 3,072 個、M2 碎片 8,256 塊 | **66,560（基準）** | 0 |
| M11 167 條、VIA10 27,722 個、141 個 bump 的 RV 1,323 組 | **66,560（基準）** | 0 |

- **IR drop（125 °C，核心電流 336 mA）：VDD 9.084 mV、VSS 5.996 mV**，約 1.1%。
- 最差點 (256, 963) 在左緣 SRAM 下方的那排標準元件：M5 在 y=962.1 斷開，rail 在 y=963.1，只能靠 M1/M2 從旁邊供電。
- 每個 bump 供電 0.002–13 mA。抽查 6 個，RV 都有接上，差異來自各區的用電量。
- 報告：`q5.log`、`c3.log`、`l1.log`、`g1`–`g4.log`、`p1`–`p4.log`、`ir4.log`。
- `ct2` 的記憶體裡還有分析用的供電點，不要拿它存檔，之後從 `cts_pg` 複製。

**M2 rail 和 bump 供電的試驗（2026-12-25 03:32–04:18，在第二個 ICC2 的舊副本 `CHIP_N:cts` 上）：**

| 步驟 | `check_pg_drc` | 浮接 |
|---|---|---|
| 原本 | M4 66,560（基準）+ M2 間距 234,431 | 0 |
| M2 rail 33,227 條從 0.09 改成 0.064 µm | M4 66,560 + M2 最小寬度 3,072、最小邊長 6,144 | — |
| 清掉 SRAM 旁 rail 端點的 VIA1 3,072 個、M2 碎片 8,256 塊 | **66,560（基準）** | 0 |
| 加 M11 電源線 167 條、VIA10 27,722 個、bump 的 RV 1,323 組 | **66,560（基準）** | 9 個 bump |

- 原因：M2 rail 寬 0.09 µm 會被當成寬金屬，和標準元件內部 M2 要留 0.081；改成 0.064 就適用一般間距。
- M11：直向、寬 4、間距 4.064、VDD/VSS 週期 16.128 µm，延伸到最外圈 ring。
- 150 個空的 bump 照 `add_virtual_pad.tcl` 的棋盤格分配，接通 141 個（VDD 70、VSS 71）。最外側兩行的 9 個下面沒有 M11，不接。
- IR drop（供電點放在接通的 bump 的 AP 上，核心電流 258 mA）：**VDD 2.328 mV、VSS 2.241 mV**。只靠 6 個 pad 時約 90 mV（另一份 netlist，297 mA）。
- 待確認：RV 目前打在整個 bump 底下，bump 下方能不能放 RV 要用 ICV 的 DRC 確認；不行的話只留 AP pad 邊緣的 RV。
- 腳本：`script/tcl/m2_rail.tcl`、`script/tcl/pg_bump.tcl`。`pg_fix.tcl` 的 `del` 加上先關閉錯誤資料，否則 `check_pg_drc` 會報 ERRDM-006。
- 試驗存檔：`CHIP_N:pgx.design` 只有 M2 rail 的修正；M11 和 bump 只在記憶體裡，沒有存檔。報告：`04_APR/q/` 的 `d3`–`d5.log`、`e4`、`e5.log`、`ir3.log`。

### 加 reset synchronizer 後重跑（2026-12-25 14:10 開始）

- 原因：`rst_n` 從 pad 直接推約 6 萬顆 FF，和 `OUT` 需要的早 clock 互相衝突，兩邊不能同時過。
- `IO_REG.sv`：`rst_n` 只進兩顆 FF（`rst_sync`），輸出 `core_rst_n` 給 `IO_REG` 和 `TOP`。reset 立刻生效，放開後晚 2 個 cycle。
- `pad_ready` 的 reset 值從 1 改成 0：內部 reset 會比 `rst_n` 晚放開，這段時間不能讓 host 送資料。
- `CHIP.v`：`u_TOP.rst_n` 改接 `core_rst_n`。testbench 沒改。
- RTL 模擬（`01_run`，`rst.log`）：28/28 通過，164,271 cycle，每個測試多 2 個。
- 上一版的合成結果留在 server 的 `02_SYN/r2/`。

**合成（14:18–15:54，`02_run`）：**

| 項目 | 結果 |
|---|---|
| `clk` WNS | +0.10 ns |
| `IN` WNS | +0.32 ns |
| `OUT` WNS / TNS / 條數 | −0.13 / −1.07 / 8 |
| hold WNS / TNS / 條數 | −0.06 / −192.33 / 6,665（留給 CTS 後修） |
| trans / cap | 0 / 0 |
| 面積 / leaf cell | 977,360 / 425,215 |

- netlist 裡 `rst_n` 的 pad 只接 `rst_sync` 的 2 顆 FF。
- SDC 和上一版相同，只有產生時間不同。
- Gate sim（`gate_rst.log`）：28/28 通過，164,299 cycle，timing violation 0。模擬 clock 是 100 MHz，1 GHz 仍要看 STA。

**APR 01、02（library `CHIP_R3`，15:57–16:28）：** 指令取自上一版的 `icc2_command.log`，放在 server 的 `04_APR/r3/x1`–`x6`。舊的 `CHIP.v`、`CHIP.sdc` 改名成 `CHIP_R2.v`、`mcmm/CHIP_R2.sdc`，`CHIP_R2` library 保留。

| 步驟 | `check_pg_drc` | 浮接 |
|---|---|---|
| ring、strap（清理後） | 66,560（基準） | 0 |
| M1/M2 rail（清掉 970 VIA1，再清 970 VIA1 + 2,910 段 M2） | 66,560（基準） | 0 |
| M9/M10 | 66,560（基準），缺 24 個 via（和上一版相同） | 0 |

**APR 03：** 16:32 開始 `place_opt`。這次先設 `ccd.adjust_io_clock_latency false`，不讓工具在擺放時移動 IO 的時脈參考點。

| 項目（18:32 完成，跑 2 小時） | `CHIP_R3` |
|---|---|
| `clk` WNS / TNS / 條數 | −0.0006 / −0.004 / 48 |
| `IN` WNS | +0.01 |
| `OUT` WNS / TNS / 條數 | −0.011 / −0.011 / 1 |
| hold WNS / TNS / 條數 | −0.05 / −0.50 / 57 |
| max cap | 55 條 net |
| 壅塞（overflow GRC） | 0.40%（H 0.73%、V 0.06%） |
| 合法性、浮接 | 通過、0 |
| 標準元件 / 面積 | 420,721 / 982,056 |

- 固定 IO 參考點後，`place_opt` 自己把 8 顆輸出 FF 的 clock 提前 0.19–0.25 ns（`b0.log`），所以 `OUT` 幾乎過了。
- CTS 因此不再加手動的 0.22/0.17 `set_clock_balance_points -delay`，加了會重複。也不需要 `RST` path group。

**APR 04：** 18:37 開始 `clock_opt -to build_clock`。上一版的報告 log 備份在 server 的 `04_APR/r2log/`。

`clock_opt -to build_clock` 19:15 完成（38 分鐘），存成 `cts_bld`：

| 項目 | `CHIP_R3` | 上一版最終 |
|---|---|---|
| clock latency / skew（max corner） | 0.78 / 0.32 | 0.96 / 0.45 |
| `clk` WNS / TNS / 條數 | −0.120 / −2.86 / 577 | −0.06 / −1.49 / 339 |
| `IN` WNS | 0.00 | +0.01 |
| `OUT` WNS / TNS / 條數 | −0.074 / −0.33 / 8 | −0.14 / −0.62 / 8 |
| hold WNS / TNS / 條數 | −0.057 / −5.13 / 530 | −0.007 / 12 條 |

- IO 參考點 0.63/0.66 和 latency 中位數 0.676 相符（差在 OCV），這次沒有跑掉。
- `OUT` 剩下的原因：8 顆輸出 FF 的 latency 是 0.46–0.52，只提前 0.15–0.21 ns，還差 0.02–0.07。這些 FF 的輸入端有 0.04–0.15 ns 餘裕。
- 19:27 起兩邊同時跑：
  - 主線 `CHIP_R3`：`clock_opt -from route_clock -to final_opto`。
  - 對照組 `q/CHIP_R3B:ct`：從 `placement` 重建 clock tree，8 顆輸出 FF 另加 `set_clock_balance_points -delay` 0.07（max）、0.05（min）。

| 版本 | `clk` | `IN` | `OUT` | hold |
|---|---|---|---|---|
| 對照組 `CHIP_R3B:cts2_bld`（20:11，clock tree 剛建好） | −0.057 / −1.59 / 399 | −0.0001 / 1 條 | −0.010 / −0.03 / 5 | −0.049 / −6.26 / 686 |
| 主線 `CHIP_R3:cts_opt`（20:49，`final_opto` 完） | −0.317 / −2.77 / 166 | −0.05 / −0.07 / 5 | −0.035 / −0.14 / 8 | −0.009 / −0.02 / 6 |
| 主線 `CHIP_R3:cts_eco`（長線插 buffer 後） | −0.06 / −0.25 / 154 | −0.05 / −0.07 / 5 | −0.03 / −0.14 / 8 | 6 條 |

- 主線的 −0.317 來自同一條 net：`copt_gre_net_56478`（UB 的 `D[30]`）從 y=557 走到 y=1058，500 µm 沒有 buffer。`final_opto` 最後一次重繞線後才出現。
- 修法：`add_buffer_on_route $net N16ADFP_StdCell/BUFFD8BWP16P90LVT -repeater_distance 168 -first_distance 168 -snap_to_sites -respect_blockages -only_global_routed_nets`，插了 3 顆。還沒跑合法性檢查。
- **待處理：** 目前沒有設訊號最高繞線層，M10 有 49 段、M11 有 36 段訊號線。M11 要留給 bump 電源線，繞線前要設 `set_ignored_layers -max_routing_layer`。

**採用對照組。** `CHIP_R3B:ct` 的 `final_opto` 21:40 完成，每一組都比主線好，後面都用這一版（在 server 的 `q/`）：

| 項目 | `CHIP_R3B:cts` | 上一版最終 |
|---|---|---|
| `clk` WNS / TNS / 條數 | −0.032 / −0.52 / 173 | −0.06 / −1.49 / 339 |
| `IN` WNS / 條數 | −0.026 / 1 | +0.01 |
| `OUT` WNS / TNS / 條數 | −0.014 / −0.02 / 3 | −0.14 / −0.62 / 8 |
| hold WNS / 條數 | −0.006 / 3 | −0.007 / 12 |
| clock latency / skew（max） | 0.79 / 0.34 | 0.96 / 0.45 |
| max trans / max cap | 1 / 50 | |
| 合法性、浮接 | 通過、0 | 通過、0 |

| 後處理 | 結果 |
|---|---|
| M2 rail（`cts_m2`） | 240,883 個 M2 間距錯誤清到 0，PG DRC 剩 66,560（基準） |
| M11 + bump（`cts_pg`） | 141 個 bump、1,323 個 RV，PG DRC 66,560（基準），浮接 0 |
| IR drop（329 mA，125 °C） | VDD 5.316 mV、VSS 7.595 mV |

- IR drop 前要先 `remove_virtual_pads -all`，舊的供電點還在時 `set_virtual_pad` 會報 PNA-502。

**APR 05（22:12 起，block `rt`）：**

1. 接 bump 的 46 條 net（訊號和 IO 電源）先清掉預估繞線並鎖住，留給 AP 層的 RDL 繞線。`clk` 在 CTS 時被接了 10 段一般繞線，也清掉。
2. `set_ignored_layers -max_routing_layer M10`，M11 留給電源。
3. `check_routability`：沒有元件重疊、沒有被擋住的 pin。
4. 載入 `route_app_options.tcl` 和天線規則，存成 `rt_setup`。
5. 22:17 開始 `route_auto`。

| 05 的結果 | 繞線器 DRC / `check_routes` | 天線 | `clk` setup | `IN` | hold |
|---|---|---|---|---|---|
| `rt_auto`（23:01，44 分鐘） | 114 / 347 | 254 | −0.39 / −644 / 12,402 | −0.10 / 4 條 | −0.09 / −7.67 / 612 |
| `ropt1`（23:42，31 分鐘） | — / 532 | 280 | −0.11 / −19.95 / 2,102 | −0.03 / 2 條 | −0.02 / −0.15 / 40 |

- `OUT` 兩次都過。
- 繞線後變差的主因是串音：關掉 `time.si_enable_analysis` 量，`clk` 的 TNS 從 −644 變成 −16.6（−0.23，643 條）。最差路徑的串音延遲加起來 0.38 ns，在 `u_WMEM_Wrapper` 裡用 D1/D2 buffer 推的長線。
- `ropt1` 的 DRC 主要是 M2 同 net 間距 191、M2 short 73、M6 forbidden pitch 82，分散各處。
- 天線違反在 M9（206）、M8（41）、M7（23）。元件庫沒有天線二極體，要靠換層或插 buffer。

**Bump：**
- 訊號 26 條：`route_rdl_flip_chip`，AP 寬 6 µm，open 0（`tcl/bump_signal.tcl`，存成 `rt_rdl`）。
- 電源 pad 的 20 顆 bump 掛在 `_default_rdl_*` net 上，沒有接到 pad，VDDPST（1.8 V）整顆晶片沒有 bump 供電。`route_rdl_flip_chip` 只接受一條 net 對一個 pad 腳，VDDPST 有 36 個腳，所以會跳過。
- 改法（`tcl/bump_power_pad.tcl`，存成 `ropt1_pg`）：10 顆改接 VSS、3 顆改接 VDD，用 M11–AP via；4 顆接 VDDPST，從 pad 的 M11 著陸區畫 AP 直線到正前方的 bump。`0_0`、`4_0`、`9_13` 上方沒有 M11，沒接。
- AP 線要完整蓋住 3.6 µm 寬的著陸區，沒蓋滿時 `create_pg_vias` 會因 DRC 拒絕。
- 之後 PG DRC 66,560（基準），VDDPST 浮接 0。

第二輪 `route_opt` 23:56 開始，打開 `route_opt.flow.enable_ccd`（原腳本是關的）。違反分散在 ACC、PE 的 `psum`、SRAM 輸入等很多組，每條都不大。

| 05 的結果（續） | DRC（`check_routes`） | 天線 | `clk` setup | `IN` | hold |
|---|---|---|---|---|---|
| `ropt2`（00:13，18 分鐘，CCD 開） | 388 | 235 | −0.05 / −3.20 / 780 | −0.02 / 2 條 | −0.01 / −0.03 / 26 |
| `ropt2d`（增量 `route_detail`，7 分鐘） | 117（繞線器自己數是 39） | 66 | −0.17 / −7.74 / 945 | −0.02 / 2 條 | −0.01 / −0.03 / 26 |

- `ropt2` 裡 UB 讀出 → `r_data` 是 −0.05，`r_data` → UB 寫入是 −0.03，前後兩級都違反，不能靠移動 clock 互相借時間。
- UB → `r_data` 的最差路徑，光是 mux 後面的中繼 buffer 就走了約 0.33 ns，是跨晶片的距離問題。所以改 RTL，整個流程重跑。

## 第三次改 RTL：關鍵路徑加暫存器（2026-12-26）

| 檔案 | 改動 | 多的拍數 |
|---|---|---|
| `UB_Wrapper.sv`、`WMEM_Wrapper.sv` | 每 8 個 bank 一組，各組有自己的輸入暫存器和 8 選 1 輸出暫存器，最後再選組、存一次。讀取從 1 拍變 4 拍 | 讀取 +3 |
| `RPE.sv` | 乘法和加法中間加一級 | +1 |
| `ACC.sv` | 累加拆成「讀出」和「相加寫回」兩拍；`acc_o` 改成暫存器輸出 | +1、+1 |
| `OP.sv` | 18 bit 乘數拆成高低 9 bit 兩個乘法，下一拍再相加 | +1 |
| `TPU.sv`、`TSC.sv` | 對齊 mask 和 valid；`SRAM_LAT`、`RESULT_LAT`、`OP_LAT` 等常數跟著改；讀 UB 一次只發一筆 | |

- RTL 模擬 28/28 通過，164,912 cycle（原本 164,271，多 0.4%）。testbench 沒改。
- server 的舊 RTL 放在 `01_RTL/old/`，舊 netlist 放在 `02_SYN/Netlist_r3/`。
- `script/tcl/macro_place.txt`：SRAM 的位置和方向都沒變，只重新分配 bank 編號，讓同一組的 8 個 bank 相鄰（原本是散的）。server 的舊檔是 `mp_r3.txt`。
- 新的 library 叫 `CHIP_R4`，指令檔在 server 的 `04_APR/r4/`。

### 新 netlist 的合成與 gate sim（2026-12-26 00:30–02:05）

| 項目 | 上一版 | 這一版 |
|---|---|---|
| `clk` setup | +0.10 | +0.10 |
| `IN` setup | +0.32 | +0.32 |
| `OUT` setup | −0.13 / 8 條 | −0.13 / 8 條 |
| hold（CTS 前） | −0.06 / 6,665 條 | −0.08 / 12,592 條 |
| 面積 | 977,360 | 995,883（+1.9%） |

- SRAM 160 顆，名稱沒變。gate sim 28 / 28 通過，164,940 cycle，沒有 timing violation（模擬 clock 約 100 MHz）。
- SDC 和上一版只差產生時間。

### `CHIP_R4` 01–02（2026-12-26 01:47–02:14）

- SRAM 160 顆固定；VDD、VSS 浮接 0；PG DRC 66,560（全是 SRAM 內部的 M4）；VDD VIA5 缺 24 個，和 `pns.tcl` 記的一樣。
- `place_opt` 前把 `Mfunc:max` 的 setup uncertainty 從 0.10 加嚴到 0.14，留給繞線後的串音。`cts_setup.tcl` 會把它設回 0.10，所以只有 `place_opt` 有加嚴，CTS 沒有。

### 上一版 netlist 繼續收斂的結果（保底，`q/CHIP_R3B`）

每一輪都是增量 `route_detail` 清 DRC，再跑 `route_opt`。

| block | `clk`（最差／總和／條數） | DRC | 天線 |
|---|---|---|---|
| `ropt2` | −0.05 / −3.20 / 780 | 388 | 235 |
| `ropt3` | −0.03 / −0.94 / 325 | 192 | 57 |
| `ropt4` | −0.02 / −0.29 / 126 | 114 | 22 |
| `ropt5` | −0.01 / −0.15 / 57 | 88 | 14 |
| `ropt6` | −0.01 / −0.05 / 26 | 82 | 9 |

### 刪除的舊 library（2026-12-26，Marco 同意）

`CHIP`、`CHIP_R2`、`CHIP_R3`、`pna_output`、`q/CHIP_N`、`q/pna_output`。`04_APR` 從約 25 GB 降到 6.9 GB。保留 `q/CHIP_R3B`。

第二批（同日，Marco 同意）：`02_SYN_old`、`02_SYN/r0`、`r1`、`r2`、`03_GATE/simv.daidir`、`03_GATE/csrc`、`CHIP.v.old`、`CHIP_R2.v`、`r2log`，約 3.9 GB。`q/CHIP_R3B`、`02_SYN/Netlist_r3`、`CHIP_R3.v` 等 `CHIP_R4` 繞線收斂後再決定。

### `CHIP_R4` 03–04（2026-12-26 02:15 開始）

`placement` 的 setup 用 0.14 ns uncertainty 算，CTS 之後都是 0.10。

| 階段 | `clk` | `OUT` | hold | 其他 |
|---|---|---|---|---|
| `placement` | −0.00 / 10 條 | −0.04（`IN` 和 `OUT` 合計 7 條） | −0.03 / −1.16 / 206 | 壅塞 0.52%，合法性通過，浮接 0 |
| `cts_bld` | −0.06 / −0.30 / 66 | −0.02 / −0.09 / 7 | −0.06 / −13.14 / 1,047 | latency 0.82、skew 0.35 |
| `cts`（05:47） | −0.02 / −0.04 / 51 | −0.03 / −0.09 / 7（`IN` −0.02 / 1） | −0.02 / −0.05 / 25 | latency 0.78、skew 0.32，浮接 0；trans 1–3、cap 50 |

- 擺放合法性通過；M2 rail 修正後 PG DRC 從 346,168 回到 66,560（全是 SRAM 內部的 M4），浮接 0。
- 補 M11 和 bump（VDD 70 顆、VSS 71 顆）後 PG DRC 和浮接不變。IR drop：VDD 5.17 mV、VSS 5.25 mV（上一版 5.32、7.60）。
- 06:22 開始 `route_auto`。

### `CHIP_R4` 05 繞線（2026-12-26 06:22 開始）

| block | `clk`（最差／總和／條數） | `IN` | `OUT` | hold | trans / cap | DRC | 天線 |
|---|---|---|---|---|---|---|---|
| `rt_auto`（06:53） | −0.36 / −124.08 / 3,136 | −0.13 / 5 | 過 | −0.10 / −27.67 / 1,811 | 55 / 22 | 303 | 55 |
| `ropt1`（07:25） | −0.10 / −2.85 / 765 | −0.01 / 2 | −0.01 / 6 | −0.03 / −0.41 / 128 | 11 / 11 | 170 | 171 |
| `ropt2`（07:52） | −0.02 / −0.27 / 127 | −0.00 / 1 | −0.01 / 5 | −0.01 / −0.03 / 22 | 1 / 9 | 114 | 10 |
| `ropt3`（08:10） | −0.00 / −0.01 / 27 | −0.00 / 1 | −0.01 / 5 | −0.00 / −0.00 / 11 | 1 / 9 | 106 | 10 |
| `ropt5` | −0.00 / −0.00 / 20 | −0.00 / 1 | −0.01 / 5 | −0.00 / −0.00 / 8 | 1 / 9 | 約 100 | — |
| `ropt5_fp`（09:12） | 未重量 | | | | | 10 | 5 |
| `ropt6`（09:35，targeted CCD） | −0.0007 / 19 條 | −0.0085 / 2 | −0.004 / 1 | −0.0001 / 7 條 | 1 / 9 | 0 | 6 |
| `ropt7`（09:55） | −0.0157 / 11 條 | 過 | −0.004 / 1 | −0.0005 / 2 條 | — | 5 | 6 |
| `ropt8`（10:15） | −0.0206 / 1 條 | 過 | −0.004 / 1 | −0.00003 / 1 條 | — | 1 | 6 |
| `eco1`（10:34） | 0 條 | 過 | −0.0049 / 1 | −0.0005 / 6 條 | — | 0 | 6 |
| `eco2`（10:48，放棄） | −0.0033 / 23 條 | 過 | −0.0088 / 2 | −0.0058 / 75 條 | — | 2 | 8 |
| `eco3`（11:12） | −0.0088 / 1 條 | 過 | −0.0167 / 1 | −0.0005 / 6 條 | — | 6 | 0 |
| `eco4`（11:26） | 0 條 | 過 | −0.0028 / 1 | −0.0005 / 6 條 | — | 0 | 0 |
| **`eco5` = `route`（11:49）** | **0 條** | **過** | **過（最差 +0.0021）** | **0 條** | — | **0** | **0** |
| **`route2`（14:02）** | **0 條** | **過** | **過（最差 +0.0011，`host_ready`）** | **0 條（最差 +0.0005）** | — | **0** | **0** |

- 上一版同階段：`rt_auto` `clk` −0.39 / −644 / 12,402；`ropt1` −0.11 / −19.95 / 2,102。
- 26 條訊號 bump 全部接上。`ropt1_pg` 接好電源 pad 的 bump。
- **M6 Forbidden Pitch**：剩下的 DRC 幾乎都是這種。M6 上的電源 via 是固定的，又不在繞線 track 上，旁邊那條 track 的訊號線一定會犯規，多跑幾輪也清不掉。在每個錯誤位置加 M6 routing blockage（`fpb*`）再重繞，99 個降到 6 個。
- **`OUT` 卡在 −0.014**：pad 自己就佔 0.571 ns，資料路徑沒有可以縮的，改用 targeted CCD 讓 `IO_REG` 輸出暫存器的 clock 早一點到。
- **收尾技巧**：`route_opt` 會留下不到 1 ps 的違反。`ropt7`、`ropt8` 跑的時候把 uncertainty 暫時加嚴成 setup 0.102、hold 0.011，跑完恢復 0.10 / 0.01 再量，表上都是恢復後的數字。
- **手動 ECO（從 `ropt8` 開始，腳本 `script/tcl/route_eco_r4.tcl`）**：最後幾個違反 `route_opt` 修不掉，改用手動。
  - **天線 3 條 net**（`ZBUF_420_23`、`HFSNET_1412`、`wpu_rweight[153]`，長 450–670 µm）：只在接收端補一顆或在中間補一顆都不夠，每段要壓到約 150 µm 以內。最後用 `BUFFD16` 切成 4–5 段，一次清到 0。
  - **`host_data_o[4]`**：
    - 換 buffer 尺寸最多只省 0.2 ps。
    - 給這顆 FF 專屬的 clock buffer（`eco2`）會拖慢整個 clock 分支，多出 23 條 setup 和 75 條 hold，已放棄。
    - 有效的做法是兩顆 buffer 換成一對 `INVD16`，線改兩倍寬並限制在 M8 以上。
  - **`n903`**（260 µm，串音多 0.13 ns）：中間補一顆 `BUFFD8`。
  - **`HFSINV_1016_18767`**：`INVD1` 一級就 0.34 ns，換 `INVD2` LVT。
  - **hold 6 條**（都不到 0.5 ps，SRAM 輸入腳）：各補一顆 `BUFFD2BWP20P90`，這些腳的 setup 餘量有 387 ps 以上。
- **`route` 的最終檢查**：
  - setup / hold 違規 0 / 0，short 0，open 0，擺放違規 0，PG 浮接 0。
  - PG DRC 66,560，和基準一樣，全是 SRAM 裡的 M4 間距。
  - 餘量很薄：`host_data_o[4]` 只有 +2.1 ps，SRAM 的 hold 也是剛好過，之後的步驟若動到繞線要重量。
- **M6 pitch 用的 blockage 要記得移掉**：`check_pg_drc` 會把每一塊都算成一個「M6 illegal overlap」，這次多報 111 個，移掉就回到基準。
- **max cap 9 個**都是接固定 0/1 的 tie net。其中 4 條是合成留下的單顆 tie cell 推很多負載（最大 1.66 pF，上限 0.026），不影響時序，要不要拆成多顆還沒決定。
- **桌面 1 的 ICC2 時序不可信**：它先開過 `CHIP_R3B`，同一個 `ropt3` 算出 −0.09 / −172 / 8,109；全新的 ICC2 算出 −0.00 / −0.01 / 37，和主流程一致。要核對時序就開新的 ICC2（`q2/`）。

### 放 filler 前補餘量：`route2`（2026-12-26 12:48–14:02）

腳本：`script/tcl/route_margin_r4.tcl`。從 `route` 開始。

- 原因：filler 會讓寄生電容變一點點（不到 1 ps），`route` 的餘量不夠，第一次放完 filler 有 3 條 setup 違反（最多 −0.59 ps）。
- 每條餘量不到 2 ps 的路徑，把最慢的一顆 SVT 換成同尺寸 LVT，擺放不變。第一輪 151 顆，第二輪 7 顆。
- 全加器 `U2087` 換 LVT 後 SUM 輸出太快，hold 差 3.1 ps。換回 SVT，改換同路徑的 `ctmTdsLR_1_109671`。
- hold 餘量低於 0.7 ps 的補 11 顆 `BUFFD2BWP20P90`。
- `host_data_o[5]`、`[7]` 的輸出線改兩倍寬（`W2`）。`[5]` 的驅動腳旁一直留 1–2 個同線間距違規：層數下限讓繞線器不能在 M2–M6 挪位置。長線走上 M10 後拿掉下限，再跑一次 `route_detail -incremental`，就清到 0。

## 06 DFM（2026-12-26 14:02–15:06）

腳本：`script/06_dfm.tcl`、`script/tcl/create_fillers.tcl`。

- **filler 清單要自己由大排到小**：用萬用字元會照字母順序（16、1、2、3…），放出 307 萬顆 FILL1。改完總共約 104 萬顆（SVT 887,525、LVT 約 15.6 萬）。
- **`create_stdcell_fillers` 遇到填不了的洞會提早停**：(1117.48, 1082.30) 有一個 2 格的洞，兩邊各是 3 格寬的 LVT 和 SVT，放哪種都違反最小 VT 寬度。把 `u_TOP_u_TPU_u_RSA/U17853` 換成 LVT 後補上，後面沒填到的約 220 顆也一起補完。放完要看記錄裡有沒有 `skipping the location`。
- **文字標籤**：`add_io_text_adfp.tcl` 已經把 26 個訊號和 VDD、VSS、VDDPST 都標在 AP bump 上，舊腳本寫死座標的 TEXT4、TEXT5 不用加。12 顆沒接線的 bump 會產生空標籤，已刪。

| `dfm` 檢查 | 結果 |
|---|---|
| setup / hold 違規 | 0 / 0 |
| 繞線 DRC / antenna | 0 / 0 |
| LVS（short / open / floating） | 0 / 0 / 0 |
| 擺放合法性、PG 浮接 | 0 |
| PG DRC | 66,560（和基準一樣，全是 SRAM 內部的 M4；ICV 沒有報，見下方 Signoff DRC） |
| 缺 via | VDD VIA5 24 個（規劃階段就有） |
| 總功耗 | 303 mW |
| IR drop（125 °C） | VDD 5.005 mV、VSS 4.717 mV |
| max cap / max transition | max cap 9 條（tie net）；max transition 2 條：`rsa_psum[298]` 超 2.5 ps（上限 398.7）、clock 的 `ZCTSNET_4825` 超 0.04 ps（上限 100） |

- **IR drop 要先設供電點**：block 重開後 `set_virtual_pad` 不會留著，直接跑會變成只靠 6 個電源 pad，得到 93 / 85 mV，那不是真的。

## 07 輸出 GDS（2026-12-26 15:14–15:18）

腳本：`script/07_streamout.tcl`、`script/tcl/create_chip_boundary_icc2.tcl`（原本缺這個檔，自己補的）。

- `CHIP.gds` 725 MB，已併入標準元件、IO、bond pad、SRAM。
- 晶片邊界在 108;250，直接讀 GDS 確認過：1 個框，(0, 0) 到 (1819.258, 1819.008)。
- map 那行要寫 `CUSTOM_CB:CUSTOM 108 250`。原本的 `CUSTOM_CB CUSTOM 108 250` 會報 GDS-040，而且原腳本 `write_gds` 用的是 PDK 原檔，加的那行不會生效。

## 08 輸出檔（2026-12-26 15:22–15:23）

- `CHIP_pr.v`（79 MB）、`CHIP_pr_lvs.v`（79 MB）、`CHIP_pr.sdf`（478 MB）。

## Signoff DRC：ICV（2026-12-26 15:55–17:50）

腳本：`script/tcl/signoff_drc_r4.tcl`。規則檔在 `Collaterals/Tech/DRC/N16ADFP_DRC_ICV/`，天線和邏輯各一份。

```
cd icv/drc
nohup icv -i ../../CHIP.gds -f GDSII -c CHIP -host_init 8 -vue <規則檔> >& run.log &
```

| 檢查 | `CHIP.gds`（15:18） | 修正後（block `drc6`） |
|---|---|---|
| 天線 DRC | 0（CLEAN） | 還沒用新 GDS 重跑 |
| via 包覆（M7.EN.31、VIA3.EN.31、VIA5.EN.31） | 91 | **0** |
| AP 間距（AP.S.1） | 15 | **0** |
| AP 銳角（G.2） | 1 | **0** |
| bump 開口間距（CB2_FC.S.1） | 1 | 1（待決定） |
| M4 間距（M4.S.x） | 0 | 0（`drc5` 完整重跑） |
| 密度和空洞（OD、PO、CPO、M0–M11、DMx） | 約 17 萬 | 一樣，要補 dummy |

- `drc6` 只重查了 `M*.EN`、`VIA*.EN`、`AP`、`G.2`。完整規則是用 `drc5` 的 `CHIP_drc5.gds` 跑的，那時除了密度類和 CB2_FC，只剩 1 個 M7.EN。
- **ICC2 報的 66,560 個 M4 間距，ICV 一個都沒報**，當成 ICC2 的誤報。
- via 包覆：VIA6 的孔貼在加寬 M7 的邊上，ICC2 的繞線檢查抓不到。先用 `signoff_fix_drc` 修到 6 個，剩下的用暫時的 VIA6 禁止區把 via 推開。
- AP 間距：14 顆 RV via 落在 bump 八角形外的角落，沒有接到 bump，刪掉。另一個是 VDDPST 的 AP 線和 bump 斜邊的缺口，補一塊 AP。
- CB2_FC：規則要 90 µm，現在 bump pitch 120 µm、開口 60 µm，間距只有 60 µm。要改就得重排 bump。
- PO.A.4、PO.S.25 各 161 個，抽查的位置是 SRAM：提供的 SRAM GDS 裡看起來沒有 poly。
- `drc6` 時序：setup 最差 +1.01 ps；hold 有 1 條 −0.01 ps（`WMEM BANK 9 / WIDTH 3 D[5]`）。補完 dummy metal 會再變，到時候一起修。
- `drc6` 的 LVS（ICC2）：short、open、floating 都是 0。

## 補 dummy（2026-12-26 18:08–19:25）

規則檔在 `Collaterals/Tech/DUMMY/N16ADFP_Dummy_ICV/`，`FEOL`（OD、PO）和 `BEOL`（金屬）各一份，直接對 GDS 跑：

```
cd icv/feol        # BEOL 同樣做法，在 icv/beol
nohup icv -i ../../CHIP_drc6.gds -f GDSII -c CHIP -host_init 16 <規則檔> >& run.log &
cd ../..
python3 merge_fill.py CHIP_F.gds CHIP_drc6.gds icv/feol/FEOL.gds icv/beol/BEOL.gds
```

完整 ICV DRC：

| | 補之前（`CHIP.gds`） | 補之後（`CHIP_F.gds`） |
|---|---|---|
| 違反總數 | 170,150 | **7** |
| 密度和空洞 | 約 17 萬 | **0** |
| PO.A.4、PO.S.25 | 各 161 | 各 3 |
| CB2_FC.S.1（bump 間距） | 1 | 1 |

- PO 剩的 6 個是同 3 個位置，在晶片三個角落旁、pad 環邊緣約 1.4 µm 寬的細縫：(1740, 1790–1815)、(3–28, 1740)、(1740, 3–28)。
- `signoff_create_metal_fill` 不能用：訊息寫成功，但 dummy 沒有寫回設計（`get_fill_cells` 是 0，時序也完全沒變）。
- 不要用 Calibre 的 `layout filemerge -createtop` 合併：它會把元件庫裡沒用到的 cell 全部放到 (0,0)，多出 200 多萬個假違反。所以改用 `script/merge_fill.py`。
- 要算 dummy 對時序的影響，得把 `BEOL.gds` 讀回 ICC2（`script/tcl/read_fill.tcl`）。

### 補 dummy 後修時序（19:25–）

腳本：`script/tcl/fill_eco_r4.tcl`、`script/fix_feol.py`。dummy 讓線的電容變大，時序要把 dummy 讀回來再算。

| block | 含 dummy 的 setup | 含 dummy 的 hold | 說明 |
|---|---|---|---|
| `fill2` | −76 ps / 384 條 | −7 ps / 78 條 | 只補 dummy，沒修 |
| `fill3` | −49 ps / 9 條 | 86 條 | 約 640 顆慢的 cell 換 LVT、2 顆 clock 主幹 inverter 加大（clock 早到約 22 ps） |
| `fx2` | −4.0 ps / 3 條 | 0 條 | 長線加 buffer、reset 線加寬、補 hold |
| **`fill4`** | **+0.9 ps / 0 條** | **+1.0 ps / 0 條** | 再換 LVT、補 hold，重擺 filler、重補 dummy |

`fill4` 對應的 `CHIP_F3.gds`（含 dummy）：

| 檢查 | 結果 |
|---|---|
| 完整 ICV DRC（2334 條規則，`icv/d3`） | 只剩 `CB2_FC.S.1` 1 個（bump 間距） |
| ICV 天線（`icv/a3`） | CLEAN |
| ICC2 短路／斷線／浮接 | 0 / 0 / 0 |
| max_transition | 87 個，最差 0.51 ns（上限 0.44，SRAM 輸入腳） |
| max_capacitance | 29 個，其中 4 個是推 129–449 個負載的 tie cell |

- 角落 3 處 PO 違反：FEOL dummy 的陣列離 corner 還差 1.4 µm。`fix_feol.py` 把那 9 個陣列的間距拉開一點，最後一欄靠過去約 0.6 µm，違反歸零。每次重補 FEOL 都要再跑一次。
- max_transition 是真的要修：`fx4` 在 55 條左右弱驅動的長線旁加 BUFFD8（共 109 顆），max_transition 變 0，max_capacitance 剩 4 顆 tie cell。
- 只加幾顆 cell 時，用 `place_eco_cells -remove_filler_references` 只拿掉擋路的 filler，不用全部重擺。

### 最終版 `fill5`（22:47）

`fx4` 換 LVT 和補 hold 得到 `fx5`，重擺 filler（`fil5`）、重補 dummy 後存成 `fill5`。GDS 是 `CHIP_F5.gds`。

| 檢查 | 結果 |
|---|---|
| setup / hold（含 dummy） | 0 條（+0.7 ps）/ 0 條（+1.0 ps） |
| 完整 ICV DRC（2334 條規則，`icv/d5`） | 只剩 `CB2_FC.S.1` 1 個 |
| ICV 天線（`icv/a5`） | CLEAN |
| ICC2 繞線 DRC／斷線／短路／浮接 | 0 / 0 / 0 / 0 |
| max_transition | 4 條：UB 資料線 `eco_net_412_0` 0.41 ns、`eco_net_408_0` 0.40 ns（上限 0.40），clock 線 `ZCTSNET_4492`、`ZCTSNET_4515` 0.10 ns（CTS 目標 0.10） |
| max_capacitance | 4 顆 tie cell |

已從 `fill5` 重出 `CHIP_pr.v`、`CHIP_pr_lvs.v`、`CHIP_pr.sdf`（蓋掉修 DRC 之前的版本）。伺服器上的 `CHIP.gds` 還是 15:18 的舊檔，要用的是 `CHIP_F5.gds`。

### DRC waive

| 規則 | 數量 | 原因 | 決定 |
|---|---|---|---|
| `CB2_FC.S.1` | 1 | bump 間距 60 µm，規則要 90 µm；pitch 120 來自原本的 `bump` 腳本 | 專案負責人 2026-12-26 決定先 waive，pitch 不改。助教還沒確認 |

## Post-sim（1 GHz，2026-12-26 22:59 開始）

在 `05_POST` 執行 `./05_run`，用 `fill5` 的 `CHIP_pr.v` 和 `CHIP_pr.sdf`（maximum）。伺服器的記錄在 `05_POST/post.log`。

| 項目 | 結果（23:45 跑完） |
|---|---|
| 測試 | **28 / 28 PASS**，共 165,273 個 cycle |
| timing violation | 0 |
| clock 週期 | 1 ns |

- `makefile` 加了 `vcs_post`，等於 `vcs_gate` 加上 `+define+POST`。沒開 `POST` 時，`01_run` 和 `03_run` 的內容不變。
- 開 `POST` 時 `TESTBED.sv` 讀 `../04_APR/CHIP_pr.sdf`，`PATTERN.sv` 的週期從 10 ns 改成 1 ns。
- IO 時序和 STA 用同一組假設：host 的 clock 邊緣比晶片 clk 腳晚 0.642 ns，host 資料再晚 0.4 ns 到。
- 1 GHz 下 host 改在每拍結尾看 `host_ready`。原本在負緣先看 ready 再送，加上 pad 和 clock tree 的延遲後來不及。
- `CHIP_pr.v` 要排除 `pg_objects` 和 `flip_chip_pad_cells`，不然帶著 VDD/VSS 接腳，Verilog 模型編不過。
- 只跑了 maximum，min corner 的 hold 目前只有 STA 檢查過。

## LVS：ICV（2026-12-26 23:17–23:45）

腳本：`script/09_lvs.sh`（由逐行執行過的指令整理，整支沒有跑過）。用 `CHIP_F5.gds` 對 `CHIP_pr_lvs.v`。

ADFP 給的 stdcell、IO、SRAM 只有接腳，沒有電晶體，所以把 700 種 cell 當黑盒子，只比 cell 之間的接線。**cell 內部沒有驗證到。**

| 項目 | `lvs3`（照實比對） | `lvs4`（拿掉 3 種接腳） |
|---|---|---|
| 元件 | 453,249 對上，0 不符 | 同左 |
| 線 | 480,425 對上，0 不符 | 同左 |
| 對外接腳 | 29 對上，0 不符 | 同左 |
| 黑盒子接腳 | 695 種 cell 不符 | 0 |
| ICV 總結 | FAIL | **PASS** |

`lvs3` 的 FAIL 全部來自這三種接腳：電路端有、layout 裡認不到。

| 接腳 | 數量 | 說明 |
|---|---|---|
| `VPP`、`VBB` | 694 種 stdcell | 井區接腳。`CHIP_pr_lvs.v` 沒有接它們，layout 也認不到，所以**井區有沒有接好，這次 LVS 沒有驗證到** |
| `PUDELAY` | 1 種 SRAM（160 顆） | 設計裡本來就懸空 |

`lvs4` 是手動從網表拿掉這三種接腳的結果，用來確認沒有別的錯被蓋住。報告時兩份要一起講，不要只說 PASS。

## 踩過的坑（重做時先看這裡）

### LVS

| 做錯的操作 | 結果 | 正確做法 |
|---|---|---|
| `icv_nettran` 用 `-verilog-b1 VDD`，網表裡卻留著 `supply1 VDDPST ;` | `VDDPST` 被併進 `VDD`，報 1 條 open。ICC2 的網表和 layout 都沒錯 | 轉檔前在副本刪掉那一行；轉完用 `grep -c VDDPST=VDDPST CHIP.nt` 確認是 36（pad 數） |
| 直接跑 LVS，沒設黑盒子 | layout 抽出 0 顆元件，453,249 顆全部不符 | 用 `-e bb.rs`，裡面寫 `lvs_black_box_options(equiv_cells = {{"A", "A"}, ...});` |
| 以為 `-define_empty_cell_as_device BOTH` 可以處理空 cell | 結果完全一樣，白跑一次 | 還是要用上面的黑盒子清單 |
| 產生黑盒子清單後沒先看內容 | `sed` 沒抓到名稱，清單是空的；ICV 照跑，只印一行 `No equiv pair is provided` | 跑之前 `wc -l bb.rs`，應該約 700 行 |
| 執行目錄沒有 `unit.cdl` 和 `DFM/` | 規則檔找不到檔案，跑不起來 | 先在執行目錄建連結 |

### 模擬

| 做錯的操作 | 結果 | 正確做法 |
|---|---|---|
| 模擬用的 `CHIP_pr.v` 帶著電源接腳 | VCS 編譯失敗（UPIMI） | `write_verilog -exclude` 要有 `pg_objects`；LVS 用的那份才留電源 |
| gate sim 用 10 ns 通過，就當成 1 GHz 沒問題 | 沒有驗證到 1 GHz 的 setup | 1 GHz 看 STA 和 `05_run` |
| 1 GHz 時 host 在負緣先看 `ready` 再送 | 加上 pad 和 clock tree 延遲後來不及 | 每拍結尾看 `host_ready` |

### 合成與 APR

| 做錯的操作 | 結果 | 正確做法 |
|---|---|---|
| `.synopsys_dc.setup` 的 `target_library` 把 `ff0p88v125c` 排在第一個 | DC 對同名 cell 用了快 corner，合成過了，APR 換慢 corner 才大量違反 | `target_library` 只放 ss，並看 `setup_timing.rpt` 用的是哪個 library |
| 在有舊變數的 session 直接 source 腳本 | `place_macros.tcl` 的 `a` 撞名，SRAM 沒擺上去，後面全部要重做 | 腳本開頭 `unset`，每步做完先檢查再存檔 |
| 重開 block 後直接跑 IR drop | 供電點不會留著，得到 93 / 85 mV 的假結果 | 先重設供電點再跑（實際約 5 mV） |
| filler 清單用萬用字元 | 照字母排序，放出 307 萬顆 FILL1 | 自己由大排到小；放完查 `skipping the location` |
| 直接把 APR 資料夾改名 | library 記的是 ndm 的絕對路徑，打開時四個都找不到 | 改名後用 `set_ref_libs` 重新指定，再 `save_lib` |
| 繞線剛好 0 違反就去放 filler | 寄生電容變一點點，又出現 3 條違反 | 先補一點餘量再放 |

### DRC 與 dummy

| 做錯的操作 | 結果 | 正確做法 |
|---|---|---|
| 用 `signoff_create_metal_fill` | 訊息寫成功，dummy 沒有寫回設計 | 用 ICV 的 Dummy 規則檔直接對 GDS 跑 |
| 用 Calibre `layout filemerge -createtop` 合併 | 沒用到的 cell 全放到 (0,0)，多 200 多萬個假違反 | 用 `script/merge_fill.py` |
| 補完 dummy 沒重算時序 | dummy 讓 setup 掉到 −76 ps、384 條違反 | 用 `read_fill.tcl` 讀回 `BEOL.gds` 再看 STA |
| 改了繞線卻沿用舊 dummy | dummy 和新繞線對不上 | FEOL、BEOL dummy、`fix_feol.py`、合併、DRC、天線全部重做 |
| 拿 `CHIP.gds` 當最終版 | 那是 15:18 修 DRC 之前的舊檔 | 用 `CHIP_F5.gds` |

## 整理伺服器的 `04_APR`（2026-12-27，專案負責人同意）

207 個項目、約 46 GB 整理成 23 個、約 10 GB。**前面段落提到的中間 block、舊 GDS 和舊 ICV 目錄，不在下面清單裡的都已經刪除。**

| 位置 | 留下的東西 |
|---|---|
| `CHIP_R4` 的 block | `design_setup`、`die_init`、`before_pns`、`pns_m9m10`、`design_planning`、`placement`、`cts_pg`、`route2`、`dfm`、`drc6`、`fill5`、`CHIP` |
| GDS | `CHIP_F5.gds` |
| `icv/` | `f5`（FEOL dummy）、`b5`（BEOL dummy）、`d5`（DRC）、`a5`（天線）、`lvs3`、`lvs4` |
| `log/` | 以前散在最外層的記錄、報告，還有 `q`、`q2`、`r3`、`r3log`、`r4` |

- `pna_output` 已刪，要看 IR drop 就重跑。
- `log/rm.t` 是刪掉的檔案和目錄清單，`log/mv.t` 是搬走的清單。
- 之後的記錄一律寫進 `log/`，不要放最外層；每輪 DRC、LVS 完成後，把上一輪的 GDS 和 `icv/` 目錄列出來問過再刪。

## 重排 bump：`04_APRv2` 的 `CHIP`（2026-12-27）

為了修 `CB2_FC.S.1`，從 01 重做，netlist 不變，新的 library 是 `04_APRv2/CHIP`，原本的 `04_APR/CHIP_R4` 保留。

| | `04_APR/CHIP_R4` | `04_APRv2/CHIP` |
|---|---|---|
| pitch | 120 µm | **150 µm** |
| 開口 / 開口間距 | 60 / 60 µm | 60 / **90 µm**（剛好等於規則） |
| 第一顆左下角 | 79.104 | 119.616 |
| bump 數 | 196（14 × 14） | **121（11 × 11）** |
| 有接 net / 空的 | 46 / 150 | 46 / 75（預計） |

**在 server 的 `04_APRv2` 跑，由專案負責人自己執行。** 原本的 `04_APR`（`CHIP_R4`）不動。

執行（在 `04_APRv2` 開新的 `icc2_shell`）：

```tcl
source ./script/01_design_setup.tcl
source ./script/02_design_planning.tcl
source ./script/tcl/bump_map.tcl
```

- 三支都在同一個 session 跑。01、02 只有 ICC2 的主要指令，不需要 `common.tcl`（03–08 還會用到），也不會自動檢查，跑完要自己看 log。
- 正常的結果：`check_io_placement` 和 `check_finfet_grid` 都是 `No violation`；SRAM 160 顆；`find_strap` 印 `444 601`（舊 bump 排列時是 `478 601`），`find_rail1` 印 `970 0`，`find_rail2` 印 `970 2910`；浮接 0；PG DRC 66,560；VDD VIA5 缺 24 個。
- `bump_map.tcl` 會產生 `rpt_icc2/bump_map.txt`，有每顆 bump 的名稱、net 和中心座標。
- 04 的 `pg_bump.tcl` 和 05 的 `bump_power_pad.tcl` 已照這份清單重寫，見下面。
- 空的 bump 少一半，IR drop 會變大，CTS 接上 bump 後要重看。

**01、02 的結果（2026-12-27 00:52–01:20，整支腳本第一次在 ICC2 跑完，沒有 Error）：**

| 項目 | 結果 |
|---|---|
| IO、FinFET 格點 | 都是 `No violation` |
| Bump | 121 顆，46 顆有 net（訊號 26、電源 pad 20），75 顆空的；中心從 161.616 開始，每 150 µm 一顆 |
| SRAM | 160 顆固定 |
| 擺放 | 沒有漏擺的 cell，利用率 40.55%（扣掉 SRAM 和 keepout） |
| 電源 | 浮接 0；PG DRC 66,560，全部是 M4；缺 via 為 VDD 24、VSS 0 |
| PVT | 01 有 pad 電壓不符，`pns.tcl` 之後沒有 |
| IR drop（只有 6 個電源 pad） | VDD 86.1 mV、VSS 89.5 mV |

- Power ring 每組是 36 圈（腳本裡的 net 清單是 36 個），最外緣在 y = 76.856。2026-12-23 第一次手動跑時是 34 圈，最外緣在 84.856。
- bump 位置改變後，`place_io` 會把 pad 跟著移到新的 bump 旁邊。例如 `core_power2` 的 x 現在是 803.6–869.6，舊版約 770。後面寫死 pad 或 bump 座標的腳本都要重寫。
- `find_strap` 從 478 變 444，推測是 `core_power1` 移動後，原本凸出 strap 的那條 via 不再出現；清完後 DRC 一樣是基準值。
- `OPT-069`（SRAM 的 `WTSEL`、`RTSEL` 沒接 tie cell）還在，03 的 `add_tie.tcl` 之後要確認。

有 net 的電源 bump（`default_bump_array_0_` 後面的編號）：`core_power1` 10_3、9_3；`core_power2` 10_5、9_5；`core_power3` 10_7、9_7；`core_power4` 0_6、1_7；`core_power5` 0_4、1_5；`core_power6` 0_2、1_3；`io_power1` 3_0、4_0；`io_power2` 10_1、9_1；`io_power3` 6_10、7_10；`io_power4` 0_8、1_8。

**03（2026-12-27 02:19 開始，預估約 3 小時）：** 精簡版 `03_placement.tcl` 打進 server，md5 和本機相同，舊檔在 `04_APR/script`。開始前兩個 corner 的 PVT 都相符，setup uncertainty 0.14，`OPT-069` 沒有再出現。

**04、05 的 bump 腳本（已重寫，還沒在 ICC2 跑過）：**

| | 內容 |
|---|---|
| 空的 bump（`pg_bump.tcl`） | 71 顆接電源：VDD 35、VSS 36，棋盤格。`0_0`、`0_10`、`1_10`、`10_10` 下面沒有 M11，不接 |
| 電源 pad 的 bump（`bump_power_pad.tcl`） | VDD 10、VSS 4、VDDPST 4（`3_0`、`10_1`、`7_10`、`0_8`）。`4_0`、`6_10` 不接 |
| VDDPST 的 AP 線 | 用舊版線和 pad 中心的偏移換算。`io_power2` 在兩顆 bump 中間，要先往下再往旁邊，bump 斜邊的缺口直接補滿 |
| bump 角落的 RV via | 八角形外的 via 當場刪掉，不用等 signoff DRC 再清 |

- `04_cts.tcl` 改成精簡版，不用 `common.tcl`。最後的 IR drop 分析完會清掉供電點，才不會被 05 存進 block。
- **03 結果（04:05 跑完，04:31 檢查，沒問題）：** 合法性 0 違規、VDD/VSS 浮接 0、壅塞 0.51%（舊版 0.52%）；setup −0.00 / 11 條，hold −0.03 / −2.18 / 274 條（舊版 206 條，CTS 後再修）；net DRC 57 條。
  - `report_power` 是 790 mW，其中 `io_pad` 521 mW：這是 clock tree 還沒長出來，`ipad_clk` 直接推整條 clock net，工具把負載當成 1000 pF（1000 pF × 0.72² × 1 GHz ≈ 518 mW）。不是真的功耗，CTS 後再看。
  - log 裡的 `MV-223`（bump `1_0` 沒有相關電源腳）舊版也有，不影響擺放。
- **04 在 04:32 開始跑**（`source ./script/04_cts.tcl`，md5 相符）。
- **04 結果（06:32 跑完，06:37 檢查，沒問題）：**

| 項目 | 這次 | 舊版 |
|---|---|---|
| setup | −0.02 / −0.10 / 60 條 | −0.03 / −0.13 / 58 條 |
| hold | −0.01 / −0.05 / 25 條 | −0.02 / −0.05 / 25 條 |
| clock latency / skew | 0.77 / 0.30 | 0.78 / 0.32 |
| PG DRC | 66,560（全是 M4） | 一樣 |
| 空的 bump | VDD 35、VSS 36 顆接上 | VDD 70、VSS 71 |
| IR drop | VDD 6.02 mV、VSS 7.64 mV | 5.17 / 5.25 mV |

  - 加完 M11 後 VDD 多了 1 條浮接的線：最右邊的 M11 strap（x = 1578.552）下面沒有 VDD 的 M10，上面也沒有 bump（舊 pitch 剛好有 bump 接到它）。已移除，`pg_bump.tcl` 補上這一步。
  - 優化中途 setup cost 會突然跳到幾百（這次 352，舊版 590），下一階段就降回 1 以下，不用停。
- **05 在 06:37 開始跑**（`source ./script/05_route.tcl`）。

| block | setup（最差／總和／條數） | hold | DRC | 天線 |
|---|---|---|---|---|
| `rt_auto`（07:09，繞線 27 分鐘） | −0.33 / −123.26 / 3,322 | −0.09 / −28.02 / 1,905 | 323 | 52 |
| `ropt1`（07:36） | — | — | 109 | 166 |
| `ropt2`（07:59） | −0.03 / −0.25 / 146 | −0.01 / −0.05 / 36 | — | 4 |
| `ropt3`（08:16） | −0.01 / −0.02 / 32 | −0.01 / −0.01 / 16 | 90 | 4 |
| `ropt4`（08:36） | −0.00 / −0.00 / 24 | −0.01 / −0.01 / 16 | 90 | 0 |
| `ropt5`（08:47） | −0.00 / −0.00 / 24 | −0.01 / −0.01 / 16 | 89，加 `fpb*` 後 7 | 0 |
| `ropt6`（09:13） | −0.01 / −0.03 / 9 | −0.00 / −0.00 / 2 | 3 | 0 |
| `ropt7`（09:30） | −0.00 / −0.00 / 2 | 0 條 | 1 | 0 |
| `ropt8`（09:42） | −1.6 ps / 2 條（`busy`、`host_data_o[6]`） | 0 條 | 1 | 0 |
| **`route`（11:28）** | **0 條（最差約 +2.9 ps）** | **0 條（最差約 +2.0 ps）** | **0** | **0** |

  - 26 條訊號 bump 都用 AP 接上，open 0。20 顆電源 pad 的 bump 照腳本接好，VDDPST 浮接 0，AP 線沒有碰到別的 net。
  - `io_power2` 的補片原本 42 µm 高，`check_pg_drc` 多報 1 個 AP 最大寬度。改成 30 µm，腳本和 block 都已改，`route` 的 PG DRC 回到 66,560。
- **手動 ECO（09:45–11:28，記錄在 `script/tcl/route_eco_v2.tcl`）**，`ropt8` 到 `route`：
  - 先替 dummy metal 留餘量：餘量不到 10 ps 的路徑換 LVT（1,470 + 225 + 36 顆），142 條慢線旁邊各加一顆 `BUFFD8`。
  - clock pad 後面的主幹加大兩顆（`ccd_setup_inst_118926`、`ZCTSINV_2678173_94457`），整片 clock 提早，8 條輸出從 −1.6 ps 變成 +22 ps 以上。輸入端會少掉同樣的量，所以輸入 pad 後面的長線加 `BUFFD8`。
  - **hold 和 setup 餘裕都少的端點**：短路徑和關鍵路徑只在最後一級 XOR 會合，buffer 要加在短路徑進入的那支腳（setup 餘裕 750 ps），不能加在端點。
  - 天線：245 µm 和 380 µm 的線，中間加 `BUFFD8`；分支很長時，再放一顆在驅動旁邊。
  - 最後一個 M6 pitch 會沿同一個 track 平移，擋一格擋不完，要擋整段 track。加完禁止區要用 `route_detail -incremental true`，不要帶 `-initial_drc_from_input`，不然它看不到壓在禁止區上的線。
  - `fix_hold` 原本每加一顆 buffer 就重算整片時序，幾百顆要跑好幾小時。改成先查完餘裕再一次加，一分鐘內做完。
**06（2026-12-27 11:28–11:58）：** filler 補滿，DRC、擺放、浮接都是 0，缺 VIA5 24 個（跟以前一樣）。功耗 303 mW，IR drop VDD 5.50 mV、VSS 7.40 mV。存成 `dfm`。

- 有一個洞 `create_stdcell_fillers` 補不進去（log 有 `skipping the location`），旁邊的 `U3742` 換成 LVT 再補一次就好。

**Via 包覆（signoff DRC）：** `check_signoff` 找到 86 個 `M7.EN.31`，`fix_signoff` 後剩 8 個，再用 `move_via6` 搬，變成 0。存成 `drc1`。`CHIP_F0.gds` 是修之前的版面，整顆 DRC 剛好也只有這 86 個，bump 間距已經過了。

**補 dummy 後的 ECO（記錄在 `script/tcl/fill_eco_v2.tcl`）：**

| 版本 | setup（最差／條數） | hold（最差／條數） |
|---|---|---|
| `drc1` + 第一版 dummy | −30 ps / 152 | −1.9 ps / 8 |
| 第 1 輪，不含 dummy | −10.5 ps / 4 | −12.9 ps / 2 |
| 第 2 輪 + 第一版 dummy | −3.9 ps / 3 | 0 條 |
| 第 3、4 輪，不含 dummy（`eco`、`dfm2`） | 0 條 | 0 條 |
| `dfm2` + 第二版 dummy | −3.8 ps / 2 | 0 條 |
| **第 5 輪 + 第二版 dummy（`fill2`）** | **0 條（+2.8 ps）** | **0 條（+0.6 ps）** |

- 第 5 輪只把 4 顆元件從 20 nm 通道換成 16 nm，VT 不變。接腳和 VT 層都一樣，繞線、filler、metal dummy 不用重做。最後差幾 ps 時先試這招。
- `fix_slow_nets` 用名稱 `ZCTS*` 跳過 clock 元件，漏掉一條，在 clock 線上加了 buffer。已移除，改成看 `net_type`。
- 還剩的：21 條 tie 線的 max_capacitance（固定值，不影響時序）；1 個 clock 腳的 max_transition（`BANK_GEN_2__WIDTH_GEN_2__u_Unified_Buffer/CLK`，超過 0.10 ns 不到 5 ps）。

**輸出檔對照：**

| 檔案 | 來源 |
|---|---|
| `CHIP_pr.v`、`CHIP_pr_lvs.v`、`CHIP_pr.sdf` | `fill2`（含第二版 dummy 的寄生） |
| `CHIP3.gds` | `fill2` 拿掉讀進來的 dummy |
| **`CHIP_F3.gds`** | `CHIP3.gds` 加 FEOL、BEOL dummy，**最終版** |

**Signoff 結果：**

| 檢查 | 結果 |
|---|---|
| ICV DRC（`icv/d3`） | **CLEAN**，2,334 條規則，沒有 waive，`CB2_FC.S.1` 也過 |
| 天線（`icv/a3`） | **CLEAN** |
| STA（`fill3`，含最終 dummy） | setup 0 條（最差 +2.8 ps）、hold 0 條（最差 +0.6 ps） |
| LVS（`icv/lvs3`、`icv/lvs4`） | 453,358 顆元件、480,542 條線、29 個對外接腳全部對上。`lvs3` 是 FAIL，只剩 691 種元件的 `VPP`／`VBB` 和 1 個 `PUDELAY`；拿掉這三種接腳的 `lvs4` 是 PASS |
| Post-sim 1 GHz（maximum，`05_POST/post_v2.log`） | 28 / 28 通過 |

- 最終 block 是 `fill3`（`CHIP` 內容相同），裡面的 dummy 就是 `CHIP_F3.gds` 用的那份。
- `CHIP_pr.sdf` 用前一版 dummy（`fill2`）算的，和 `fill3` 的餘量差不到 0.1 ps，沒有重寫。
- IR drop 是 `dfm` 量的，之後的 ECO 只加 buffer 和換型，沒有重跑。
- post-sim 編譯時有 `+no_tchk_msg +no_notifier`，timing check 不印訊息、也不會讓 FF 變 X。28 筆通過代表帶著真實延遲時資料正確，**不能當成 setup / hold 沒有違反**，那要看 STA。

**清理（2026-12-27 16:22，專案負責人同意）：** `04_APRv2` 刪掉 `CHIP.gds`、`CHIP2.gds`、`CHIP_F0`–`F2.gds`，和 `icv/` 的 `a0`–`a2`、`b1`、`b2`、`d0`–`d2`、`f1`、`f2`、`chk1`–`chk4`。留下 `CHIP3.gds`、`CHIP_F3.gds`、`CHIP_pr.*`，和 `icv/` 的 `a3`、`b3`、`d3`、`f3`、`fix1`、`lvs`、`lvs3`、`lvs4`。

**這次做錯的操作：**

| 做錯的操作 | 結果 | 正確做法 |
|---|---|---|
| 沿用舊版 `fix_feol.py` 的座標 | 角落多出約 2,500 個 FEOL dummy 的違反 | 座標跟著 floorplan 走，這次只要修左上角 3 個陣列；換 floorplan 要重新對 |
| 修完 via 沒存檔就再跑 `signoff_check_drc` | 它讀的是硬碟上的 block，還是報原本的 86 個 | 先 `save_block`（已寫進 `check_signoff`） |
| `signoff_check_drc` 用專案的 `stream_out_map` | ICV 看不懂 `CUSTOM_CB:` 那行，報 GDS-017 | 用 PDK 原本的 map |
| 在 bash 跑 `10_fill_drc.sh` | `icv: command not found` | 先進 `tcsh`，路徑只設在那裡 |

- 04 的檔案（`04_cts.tcl`、`m2_rail.tcl`、`pg_bump.tcl`）02:32 已打進 `04_APRv2/script`，md5 和本機相同；`cts_setup.tcl`、`pg_fix.tcl` 只有註解和空白不同，不用重打。03 檢查沒問題就 `source ./script/04_cts.tcl`。
- 打字的教訓：一次送超過 16 個字會改走剪貼簿，伺服器收不到，整段會不見。每個檔打完一定要比 md5。
- 05 也改成精簡版，分成兩個檔：`05_route.tcl` 跑到 `ropt8` 停下來，看剩哪些錯，手動修完再跑 `05_route_final.tcl`。`route_eco_r4.tcl`、`route_margin_r4.tcl`、`signoff_drc_r4.tcl` 裡是上次的 cell 名稱和座標，這次不能用。
- 05–10 的腳本 05:06 前都打進 `04_APRv2/script`，md5 和本機相同（`fix_feol.py`、`merge_fill.py` 用 `04_APR` 那份，邏輯相同，只差註解）。怎麼用：

| 檔案 | 用法 |
|---|---|
| `tcl/eco.tcl` | 手動修 timing 用的 proc：`swap_slowest`、`add_repeaters`、`resize`、`fix_hold`、`legalize_and_route` |
| `06_dfm.tcl` | 接 `05_route_final.tcl`，補 filler、總檢查、IR drop |
| `07_streamout.tcl` | `set GDS CHIP.gds; source ./script/07_streamout.tcl` |
| `tcl/signoff_fix.tcl` | `check_signoff`、`fix_signoff`、`move_via6`，修 via 包覆的錯 |
| `10_fill_drc.sh` | `sh script/10_fill_drc.sh fill CHIP.gds 1`，再 `drc CHIP_F1.gds 1` |
| `tcl/read_fill.tcl` | `set FILL icv/b1/BEOL.gds; source ...`，把 metal fill 讀回來看 timing |
| `08_outputfile.tcl` | 最後的 netlist 和 SDF |
| `09_lvs.sh` | `sh script/09_lvs.sh CHIP_F1.gds` |

- post-sim 的路徑（`TESTBED.sv`、`05_POST/file.f`）改指向 `04_APRv2`，server 要一起改。

## `04_APRv2` 改名成 `04_APR`（2026-12-27 21:11–21:37，專案負責人同意）

| 做了什麼 | 結果 |
|---|---|
| 查有沒有連到舊資料夾的連結 | 沒有；四個 ndm 兩邊完全相同 |
| `CHIP` 的 ndm 路徑 | 記的是絕對路徑，改名後報 `FILE-002`。用 `set_ref_libs` 重新指定，再 `save_lib`；block 沒有動 |
| `TESTBED.sv`、`05_POST/file.f` | 改回 `../04_APR/`，server 和本機都改了 |
| `icv/lvs*` 裡的 6 個絕對路徑連結 | 已改成新路徑 |
| 重算 `fill3` 的 timing | setup +2.817 ps、hold +0.629 ps，0 違反，和改名前相同 |
| Post-sim | 編譯 0 error，SDF 有讀進來，第一筆 PASS（1748 cycle，和之前相同），之後就停掉，沒有重跑全部 |
| 舊的腳本和 SDC | 包成 `04_APR/script/v1.tgz` |
| 刪除 | 舊版 `04_APR` 整個資料夾 |

## 還沒做

- 21 條 tie 線的 max_capacitance 超過上限（固定值，不影響時序）。
- 1 個 SRAM clock 腳的轉態超過上限不到 5 ps。
- 6 顆 bump 沒接線（4 顆下面沒有 M11，另外是 `4_0`、`6_10`）。
- LVS 的 `VPP`／`VBB` 認不到能不能接受，要跟助教確認。
- min corner 的 post-sim 沒跑，而且模擬關掉了 timing check，setup / hold 只有 STA 檢查。

## Gate sim（合成後 netlist，2026-12-23 18:44 完成）

- 28 / 28 通過，共 163,201 個 cycle。
- timing violation：0，時序檢查有開啟。
- 模擬的 clock 週期約 10 ns（100 MHz），不是合成目標的 1 ns，所以這次沒有驗證到 1 GHz 的 setup。1 GHz 要看 STA。
