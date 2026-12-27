# Design Planning
這一步決定晶片的樣子 : die 多大、IO pad 和 bump 放哪裡、SRAM 放哪裡、電源網路怎麼拉。**後面每一步都建立在這上面**，floorplan 一改就要從這裡重跑。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/floorplan_dark.svg">
  <img src="figs/floorplan.svg" alt="TPU floorplan">
</picture>

SRAM 是照實際座標畫的，IO pad 只表示順序，power ring 只畫示意的圈數。

## I. Floorplan
```tcl
initialize_floorplan -control_type core -side_length {1351.530 1351.296} -honor_pad_limit -core_offset {233.864}
```
- **`-side_length`** : 直接指定 core 的長寬。第一次還不知道要多大，是用 `-core_utilization 0.5` 讓工具自己算，之後就固定用算出來的尺寸，這樣 netlist 改了 die 也不會變。
- **`-core_offset`** : core 到 die 邊緣的距離，IO pad 和 power ring 都放在這一圈。Power ring 有 36 圈，每圈線寬 2 加間距 2，共 144 µm，再加上離 core 的 15 µm 和 IO pad，所以要留這麼寬。

SRAM 佔 core 約 40%，standard cell 只佔約 10%。兩個加起來就是上面的 0.5。

## II. IO Ring 與 Pad
```tcl
create_io_ring -name ioring -corner_height 78.864

source ./script/tcl/create_corner_pad.tcl
source ./script/tcl/create_power_pad.tcl
set_signal_io_constraints -file ./CHIP.io
```
Netlist 裡只有 26 顆訊號 pad，corner 和 power pad 是在這裡用 `create_cell` 加進去的 :

| 種類 | 數量 | Cell |
| :--- | :---: | :--- |
| Signal pad | 26 | 已經在 netlist 裡 |
| Core power pad | 6 | `PVDD1CDGM_V` (上下各 3 顆) |
| IO power pad | 4 | `PVDD2CDGM_H`, `PVDD2CDGM_V` (四邊各 1 顆) |
| Corner | 4 | `PCORNER` |

`CHIP.io` 決定每一邊的 pad 順序，用 `order_only` 表示只管順序，確切的位置由工具決定。**四邊是順時針排的**，左邊由下往上、上面由左往右、右邊由上往下、下面由右往左。

## III. Bump
```tcl
create_bump_array -lib_cell PAD80APB_LF_BU -delta {150 150} -origin {119.616 119.616}
place_io
create_io_filler_cells -reference_cells {PFILLER10080 PFILLER01008 PFILLER00048 PFILLER00001} -overlap_cells PFILLER00001
check_io_placement
set_fixed_objects [get_cells -hier -filter "is_io==true"]
```
Bump 是晶片對外的接點，共 11 × 11 = 121 顆 :

| 用途 | 數量 | 什麼時候接 |
| :--- | :---: | :--- |
| 訊號 | 26 | 05 |
| Power pad | 20 | 05 |
| 空的 | 75 | 04，其中 71 顆拿來供電 |

- `place_io` 會把 pad 移到自己的 bump 附近，所以 **bump 的位置一改，pad 也會跟著動**，後面寫死座標的腳本都要重寫。
- `create_io_filler_cells` 把 pad 之間的空隙補滿，讓 IO 的電源環連起來。清單由大排到小。
- `check_io_placement` 要看到 `No violation has been found`，再用 `set_fixed_objects` 把 IO 固定住。

> [!WARNING]
> **Bump 的 pitch 要先算好**
>
> 規則 `CB2_FC.S.1` 要求 bump 開口之間至少 90 µm，開口是 60 µm，所以 pitch 至少要 60 + 90 = **150 µm**。第一次用 120，到 signoff DRC 才發現不過，只能從 01 整個重做。

做完先存一份 `die_init`。

## IV. 擺 SRAM
### 設定 keepout
```tcl
set all_macros [get_cells -hierarchical -filter "is_hard_macro && !is_physical_only"]
create_keepout_margin -type hard -outer {3 3 3 3} $all_macros
create_keepout_margin -type hard_macro -outer {10 10 10 10} $all_macros
create_keepout_margin -type routing_blockage -outer {1 1 1 1} -layers {M4 M5} $all_macros
```
Keepout 是 SRAM 周圍不能放東西的範圍 :

| Type | 擋什麼 | 距離 |
| :--- | :--- | :---: |
| `hard` | Standard cell | 3 µm |
| `hard_macro` | 其他 SRAM | 10 µm |
| `routing_blockage` | M4, M5 的繞線 | 1 µm |

### 擺放
```tcl
source ./script/tcl/macro_app_options.tcl

# 第一次 : create_placement -floorplan
source ./script/tcl/place_macros.tcl

check_finfet_grid
set_fixed_objects $all_macros
```
第一次用 `create_placement -floorplan` 讓工具自己擺，160 顆 SRAM 會靠在 core 的四周，中間留給 standard cell。滿意之後把位置記在 `macro_place.txt` (名稱、方向、座標)，之後都用 `place_macros.tcl` 直接擺回去，每次結果就會一樣。

`check_finfet_grid` 檢查 SRAM 有沒有對齊 FinFET 的格點，要看到 `No violation found`。

> [!WARNING]
> `place_macros.tcl` 開頭的 `unset -nocomplain a` 不能拿掉。同一個 session 裡如果已經有變數叫 `a`，SRAM 會擺不上去，後面的 boundary cell 和 tap cell 也會跟著放錯。

## V. Boundary Cell 與 Tap Cell
```tcl
source ./script/tcl/create_boundary_cells.tcl
source ./script/tcl/create_tap_cells.tcl
```
| Cell | 放在哪裡 | 用途 |
| :--- | :--- | :--- |
| Boundary cell | Core 邊緣和 SRAM 周圍 | 保護最外圍的 cell，讓邊界符合製程規則 |
| Tap cell | 每 50.76 µm 一顆，上下兩排交錯 | 把 well 和 substrate 接到電源，避免 latch-up |

兩種都沒有邏輯功能，但**一定要在擺 standard cell 之前放**，不然會沒有位置。做完存成 `before_pns`。

## VI. 電源網路 (PNS)
```tcl
source ./script/tcl/pns.tcl
```
電從 pad 或 bump 進來，由上層的粗線往下傳，最後到 standard cell。上層金屬厚、電阻小，負責送得遠；下層只負責送到旁邊的 cell :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/pg_layers_dark.svg">
  <img src="figs/pg_layers.svg" alt="Power network by layer">
</picture>

`pns.tcl` 裡面分成六段，每畫完一段就檢查一次，錯了才知道是哪一段造成的。

### 1. 接電源腳
```tcl
connect_supply_net VDDPST -ports [get_object_name [get_pins -physical_context */VDDPST]]
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
report_pvt
```
`connect_pg_net` 會自動接好所有 cell 的 `VDD`, `VSS`，但是 pad 和 filler 的 `VDDPST` 它不認得，要先自己接。電壓一定要放在 `connect_pg_net` **之後**設定，不然會被清掉。這裡做完，01 留下來的 `report_pvt` 電壓不符就會消失。

### 2. Power Ring
```tcl
create_pg_ring_pattern ring_pattern_3_4 \
    -nets {VDD VSS} \
    -horizontal_layer M4 -vertical_layer M3 \
    -horizontal_width {2} -vertical_width {2} \
    -horizontal_spacing {2} -vertical_spacing {2} \
    -corner_bridge true
```
在 core 外面繞一圈一圈的電源線，VDD 和 VSS 交錯，共 36 圈。M3/M4, M5/M6, M7/M8 各做一組，設定都一樣。

ICC2 畫電源都是同樣的三步 :

| 指令 | 決定什麼 |
| :--- | :--- |
| `create_pg_*_pattern` | 線長什麼樣子 : 哪一層、多寬、間距多少 |
| `set_pg_strategy` | 畫在哪裡、接哪些 net、要延伸到哪裡 |
| `compile_pg` | 真的畫出來 |

### 3. Core Power Pad 接到 Ring
```tcl
set_app_options -name plan.pgroute.treat_pad_as_macro -value true
```
用 `create_pg_macro_conn_pattern` 把 6 顆 core power pad 的腳拉到 ring 上。這個指令原本是給 macro 用的，所以要先打開上面的選項，讓工具把 pad 當成 macro。

### 4. Strap (M5 ~ M8)
```tcl
create_pg_mesh_pattern mesh_pattern_5_8 ...  ;# 每層 width 1, spacing 1, pitch 8.064
```
橫跨整個 core 的網格。Pitch 8.064 是 14 個 row 的高度，這樣橫的線和 rail 的相對位置會固定。

畫完要檢查 SRAM 有沒有接到電。SRAM 的 VDD 腳很短，strap 每 8.064 µm 才一條，**有 53 顆剛好沒碰到**，所以腳本再補 10 條 VDD :
```tcl
foreach x {409.240 562.456 ...} {
    foreach l {M5 M7} {
        create_pg_strap -layer $l -direction vertical -width 1.000 -net VDD -start $x -stop $x -extend_low core -extend_high core -tag vddfix
    }
}
```

> [!WARNING]
> 這 10 個 x 座標是照現在的 SRAM 位置算的，**SRAM 只要移動過就要重算**。

### 5. Rail (M1, M2)
每一排 standard cell 上下的細電源線，cell 直接從這裡拿電，SRAM 的範圍要跳過 :
```tcl
create_pg_std_cell_conn_pattern rail_pattern -layers {M1 M2}
```

### 6. Mesh (M9, M10)
一開始只畫到 M8，IR drop 太大，所以往上再加兩層。同樣的條件下，VDD 的最大壓降少了一半，從 81.5 mV 降到 41.3 mV :

<p>
  <img src="figs/ir_drop_vdd_before_m9m10.png" alt="VDD drop before M9 and M10" width="49%">
  <img src="figs/ir_drop_vdd_after_m9m10.png" alt="VDD drop after M9 and M10" width="49%">
</p>

左邊是加之前，右邊是加之後，單位是 mV。**兩張的顏色刻度不同**，紅色分別從 73.3 和 37.1 mV 開始，要看旁邊的數字。這兩張是在 -40°C 分析的，只能用來比較前後差異，125°C 的結果在 VIII。

### 檢查與清 DRC
```tcl
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_missing_vias -nets {VDD VSS}
check_pg_drc -ignore_std_cells
```
Strap 和 rail 碰到 SRAM 邊緣時，會留下放不完整的 via 和小塊金屬，造成 DRC。`pg_fix.tcl` 會照 `check_pg_drc` 報的位置找出這些東西，再用 `del` 刪掉 :

| 指令 | 什麼時候跑 | 找到的 via / shape |
| :--- | :--- | :---: |
| `find_strap` | 畫完 strap | 444 / 601 |
| `find_rail1` | 畫完 rail | 970 / 0 |
| `find_rail2` | 刪完上面那次，重跑 DRC | 970 / 2910 |

> [!NOTE]
> **為什麼 DRC 一直有 66,560 個錯誤？**
>
> 這些全部是 SRAM 內部的 M4 間距，每顆 416 個，160 顆剛好 66,560。它們不是電源線造成的，最後 ICV 的 signoff DRC 也是乾淨的，所以把 **66,560 當成基準，多出來的才是要處理的**。

## VII. 擺 Standard Cell
```tcl
set_app_options -name place.coarse.max_density -value 0.35
create_placement
```
這裡只是粗略擺放，讓後面的 IR drop 和 congestion 有東西可以算，正式的擺放在 03。

`max_density` 是一個區域最多可以塞多滿。不設定的話工具自己選 0.60，把 cell 全部擠在中間，結果繞不過去 :

| `max_density` | Overflow 的 GRC | 估計線長 |
| :---: | :---: | :---: |
| 0.60 (自動) | 3.32% | 16.6 M |
| 0.45 | 0.92% | 19.0 M |
| **0.35** | **0.42%** | 21.1 M |

選 0.35，代價是線變長約 27%。這張表是早期 netlist 量的，只用來比較三種設定。GRC 是 global routing 時把晶片切成的小格子，overflow 就是某一格需要的線比放得下的多。

> [!NOTE]
> `report_congestion -rerun_global_router` 在電源網路畫好之後會變很慢，先開多執行緒 : `set_host_options -max_cores 8`。

## VIII. IR Drop
```tcl
save_block -as CHIP:design_planning.design
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8
```
IR drop 是電流流過電源線的電阻時掉的電壓。最後的結果是 VDD 86.1 mV、VSS 89.5 mV，**超過 0.8 V 的 10%**，不過這是預期中的 : 現在整顆晶片只靠上下 6 顆 core power pad 供電，中間離 pad 太遠。04 把 bump 接上之後會降到 10 mV 以下。

> [!WARNING]
> 看 IR drop 之前要先確認溫度。-40°C 的 SRAM 漏電很小，數字會漂亮很多，要用 125°C 的 `Mfunc:max` 分析。

## IX. 檢查與存檔
每個階段都會用 `save_block -as` 另存一份，做錯可以從中間重來 :

| Block | 做到哪裡 |
| :--- | :--- |
| `die_init` | IO, bump 擺好 |
| `before_pns` | SRAM, boundary, tap cell 擺好 |
| `before_create_straps` | Ring 和 power pad 接好 |
| `before_create_rails` | Strap 畫好，DRC 清乾淨 |
| `pns` | Rail 畫好 |
| `pns_m9m10` | M9, M10 畫好 |
| `design_planning` | Standard cell 粗略擺好 |

跑完要看的東西 :

| 檢查 | 正常的結果 |
| :--- | :--- |
| `check_io_placement` | `No violation has been found` |
| `check_finfet_grid` | `No violation found` |
| `report_pvt` | 沒有不符的 cell |
| `check_pg_connectivity` | 浮接的線、via、SRAM 都是 0 |
| `check_pg_missing_vias` | VDD 24, VSS 0。這 24 個的重疊面積太小，放不下 via，不影響供電 |
| `check_pg_drc` | 66,560，全部是 M4 |

整個 02 的腳本在 `src/04_APR/script/02_design_planning.tcl`。
