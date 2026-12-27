# Design Planning
這一步決定晶片的樣子 : 多大、IO 放哪裡、macro 放哪裡、電源怎麼拉。**後面每一步都建立在這上面**，floorplan 不好的話，之後怎麼修 timing 都很辛苦，而且一改就要從這裡全部重跑。

順序是由大到小、由外到內 :
1. 決定 die 和 core 的大小
2. 擺 IO pad 和 bump
3. 擺 macro
4. 放 boundary cell 和 tap cell
5. 畫電源網路
6. 粗略擺一次 standard cell，看繞不繞得過、供電夠不夠

## I. 決定大小
- **Die** : 整顆晶片，包含最外圈的 IO。
- **Core** : 中間放 macro 和 standard cell 的區域。
- **Utilization** : core 裡面被 cell 佔掉的比例。

Utilization 越高，晶片越小、越便宜，但是空間都被 cell 塞滿，線就繞不過去。沒有標準答案，通常第一次抓 0.5 ~ 0.7，看了壅塞的情況再調整。Macro 多的設計要抓低一點，因為 macro 上面能走線的層比較少。

```tcl
# 第一次 : 給比例，讓工具自己算大小
initialize_floorplan -control_type core -core_utilization <ratio> -core_offset {<distance>}

# 之後 : 固定大小
initialize_floorplan -control_type core -side_length {<width> <height>} -core_offset {<distance>}
```
- 第二次開始要**固定大小**。不然 netlist 一改，die 就跟著變，前面的 pad 和 macro 都要重擺。
- `-core_offset` 是 core 到 die 邊緣的距離，IO pad 和 power ring 都放在這一圈，要先算好需要多寬。

> [!NOTE]
> 有時候 die 的大小不是由 core 決定，而是 pad 太多、四個邊放不下，這種叫 **pad-limited**。反過來則是 core-limited。

> **以 TPU 為例**
>
> <picture>
>   <source media="(prefers-color-scheme: dark)" srcset="figs/floorplan_dark.svg">
>   <img src="figs/floorplan.svg" alt="TPU floorplan">
> </picture>
>
> SRAM 是照實際座標畫的，IO pad 只表示順序，power ring 只畫示意的圈數。
> ```tcl
> initialize_floorplan -control_type core -side_length {1351.530 1351.296} -honor_pad_limit -core_offset {233.864}
> ```
> 第一次用 utilization 0.5，其中 SRAM 佔約 40%、standard cell 約 10%。`-core_offset` 要放得下 power ring : 36 圈，每圈線寬 2 加間距 2，共 144 µm，再加上離 core 的 15 µm 和 IO pad。

## II. IO Ring 與 Pad
```tcl
create_io_ring -name <ring> -corner_height <height>
create_cell {<power pad 的名字>} <power pad cell>
set_signal_io_constraints -file <io constraint>
```
IO pad 圍成一圈，叫做 IO ring。Pad 的高電壓電源是一顆接一顆傳過去的，所以只有一組 IO 電源的時候，**整圈不能斷** :
- 四個角落要放 **corner cell**，把轉角接起來。
- Pad 之間的空隙要用 **IO filler** 補滿。

Netlist 裡只有訊號 pad，corner 和 power pad 沒有邏輯功能，要在這裡用 `create_cell` 加進去。數量怎麼算在 [00_prepare.md](00_prepare.md) 的 V。

## III. Bump
晶片接到封裝有兩種方式 :

| | Wire bond | Flip chip |
| :--- | :--- | :--- |
| 接點 | 只在四周，用金線接出去 | 整個表面都有 bump，晶片翻過來直接接 |
| 好處 | 便宜 | 接點多，電可以從正上方進來 |
| IR drop | 中間離電源最遠，比較差 | 每個地方都離電源很近 |

Flip chip 要多放一層 bump array :
```tcl
create_bump_array -lib_cell <bump cell> -delta {<x pitch> <y pitch>} -origin {<x> <y>}
place_io
create_io_filler_cells -reference_cells {<由大到小的 filler>} -overlap_cells <最小的 filler>
check_io_placement
set_fixed_objects [get_cells -hier -filter "is_io==true"]
```
- `place_io` 會把 pad 移到自己的 bump 附近，所以 **bump 的位置一改，pad 也會跟著動**。
- `check_io_placement` 沒有問題後，用 `set_fixed_objects` 把 IO 固定住，免得後面被移走。

> [!WARNING]
> **Bump 的 pitch 要先算好**
>
> Pitch = bump 的開口 + 規則要求的最小間距。這條規則通常只有 signoff DRC 會檢查，前面都不會提醒。Bump 一動，pad、電源網路、繞線全部要重來，所以**一開始就要去查規則**。

> **以 TPU 為例**
>
> 共 11 × 11 = 121 顆 bump，用在訊號 26 顆、power pad 20 顆，剩下 75 顆是空的，其中 71 顆之後拿來供電 :
> ```tcl
> create_bump_array -lib_cell PAD80APB_LF_BU -delta {150 150} -origin {119.616 119.616}
> ```
> 開口 60 µm，規則 `CB2_FC.S.1` 要求間距至少 90 µm，所以 pitch 是 **150 µm**。我們第一次用 120，到 signoff 才發現不過，只能從 01 整個重做。

## IV. 擺 Macro
Macro 很大又不能改，擺得好不好幾乎決定了後面的 timing 和壅塞。幾個原則 :
- **靠邊擺** : 沿著 core 的四周放，把中間留成一整塊給 standard cell。
- **Pin 朝向中間** : 讓線可以直接接到 standard cell，不用繞路。
- **相關的放一起** : 會互相傳資料的 macro 和邏輯要靠近。
- **不要留窄縫** : 兩個 macro 中間的小縫，cell 會被塞進去，但是線出不來。要嘛靠緊、要嘛留寬。

### Keepout
Macro 旁邊要留一圈空間，不然緊貼著的 cell 會繞不出來 :
```tcl
create_keepout_margin -type hard -outer {<左> <下> <右> <上>} $all_macros
```

| Type | 擋什麼 |
| :--- | :--- |
| `hard` | Standard cell |
| `hard_macro` | 其他 macro |
| `routing_blockage` | 指定層的繞線 |

### 擺放
```tcl
create_placement -floorplan       ;# 讓工具先擺一次
check_finfet_grid
set_fixed_objects $all_macros
```
通常先讓工具擺，再照上面的原則調整。滿意之後**把位置記錄下來**，之後每次都直接擺回同樣的地方，結果才可以比較。

`check_finfet_grid` 檢查 macro 有沒有對齊 FinFET 的格點。Fin 的間距是固定的，macro 沒有對齊會違反製程規則。

> **以 TPU 為例**
>
> 160 顆 SRAM 靠在 core 的四周，中間留給 standard cell。Keepout 是 standard cell 3 µm、SRAM 之間 10 µm、M4 / M5 的繞線 1 µm。位置記在 `macro_place.txt`，用 `place_macros.tcl` 擺回去。

## V. Boundary Cell 與 Tap Cell

| Cell | 放在哪裡 | 為什麼需要 |
| :--- | :--- | :--- |
| Boundary cell | Core 邊緣和 macro 周圍 | 最外圍的 cell 旁邊是空的，製造出來會跟中間的不一樣，用它擋在外面 |
| Tap cell | 每隔一段距離一顆 | 把 well 和 substrate 接到電源 |

**Latch-up** 是 well 和 substrate 之間寄生的電晶體被觸發，在 VDD 和 VSS 之間形成一條很低電阻的路，電流大到可能燒壞晶片。Tap cell 讓每個地方都離電源接點夠近，就不容易觸發。規則會規定最遠可以多遠。

```tcl
create_boundary_cells -left_boundary_cell ... -right_boundary_cell ... -top_boundary_cells ... -bottom_boundary_cells ...
create_tap_cells -distance <distance> -lib_cell <tap cell> -pattern stagger -skip_fixed_cells
```
兩種都沒有邏輯功能，但**一定要在擺 standard cell 之前放**，不然會沒有位置。

> **以 TPU 為例**
>
> Tap cell 每 50.76 µm 一顆，用 `stagger` 讓上下兩排交錯。腳本是 `create_boundary_cells.tcl` 和 `create_tap_cells.tcl`。

## VI. 電源網路
電從 pad 或 bump 進來，由上層的粗線往下傳，最後到 standard cell。上層金屬厚、電阻小，負責送得遠；下層只負責送到旁邊的 cell :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/pg_concept_dark.svg">
  <img src="figs/pg_concept.svg" alt="Power network by layer">
</picture>

| 結構 | 作用 |
| :--- | :--- |
| Ring | 圍在 core 外面，把 pad 進來的電分到四周 |
| Strap / mesh | 橫跨 core 的網格，把電送到中間 |
| Rail | 每一排 standard cell 上下的細線，cell 直接從這裡拿電 |

VDD 和 VSS 要交錯排列。線越多、越寬，IR drop 越小，但是會佔掉訊號可以走的 track，**兩邊要取捨**。

線太細還有另一個問題，叫 **EM** (Electromigration) : 電流密度太大，時間久了會把金屬原子推走，線就斷掉。所以電流大的地方，壓降過了也不能畫太細。

### 1. 接電源腳
```tcl
connect_pg_net
report_pvt
```
先讓工具知道每顆 cell 的電源腳屬於哪條電源，還沒有畫線。之後每次加了新的 cell 都要再跑一次。

### 2. 畫電源線的三步
Ring、strap、rail 都是同樣的步驟 :

| 指令 | 決定什麼 |
| :--- | :--- |
| `create_pg_*_pattern` | 線長什麼樣子 : 哪一層、多寬、間距多少 |
| `set_pg_strategy` | 畫在哪裡、接哪些 net、要延伸到哪裡 |
| `compile_pg` | 真的畫出來 |

例如畫一組 strap :
```tcl
create_pg_mesh_pattern <pattern> -layers { {{vertical_layer : <layer>} {width : <w>} {spacing : <s>} {pitch : <p>} {trim : true}} ... }
set_pg_strategy <strategy> -core -pattern {{name : <pattern>}{nets : {VSS VDD}}} -extension {{{nets : {VSS VDD}}{stop : outermost_ring}}}
compile_pg -strategies <strategy>
```
不同的結構用不同的 pattern 指令 : ring 是 `create_pg_ring_pattern`，strap 和 mesh 是 `create_pg_mesh_pattern`，接 macro 或 pad 是 `create_pg_macro_conn_pattern`，rail 是 `create_pg_std_cell_conn_pattern`。

### 3. 檢查
```tcl
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
check_pg_missing_vias -nets {VDD VSS}
check_pg_drc -ignore_std_cells
```

| 指令 | 檢查什麼 |
| :--- | :--- |
| `check_pg_connectivity` | 有沒有浮接的線、有沒有 macro 沒接到電 |
| `check_pg_missing_vias` | 兩層重疊的地方有沒有 via |
| `check_pg_drc` | 線寬和間距有沒有違反 |

建議**每畫完一種就檢查一次並存檔**，全部畫完才檢查的話，很難知道是哪一段造成的。

> [!NOTE]
> 特別注意 macro。它的電源腳是固定的，strap 的 pitch 如果剛好跨過去，就會有幾顆沒接到電，要自己補幾條。

### 4. Bump 供電
Flip chip 可以讓電從 bump 直接進來 : 在最上層金屬畫 strap，再用 via 接到上面的 bump。VDD 和 VSS 的 bump 用棋盤格交錯，兩種電源才會平均。

> **以 TPU 為例**
>
> | 結構 | 層 | 線寬 / pitch (µm) |
> | :--- | :--- | :---: |
> | Ring | M3 ~ M8 | 2 / 4，共 36 圈 |
> | Strap | M5 ~ M8 | 1 / 8.064 |
> | Mesh | M9, M10 | 2 / 8.064 |
> | Strap (接 bump) | M11 | 4 / 16.128 |
> | Rail | M1, M2 | 每個 row 一條 |
>
> 一開始只畫到 M8，VDD 的壓降太大，所以往上再加 M9, M10，同樣條件下從 81.5 mV 降到 41.3 mV。這兩個數字是在 -40 °C 量的，只能比較前後差異，不能跟 VIII 的 125 °C 比。左邊是加之前，右邊是加之後 :
>
> <p>
>   <img src="figs/ir_drop_vdd_before_m9m10.png" alt="VDD drop before M9 and M10" width="49%">
>   <img src="figs/ir_drop_vdd_after_m9m10.png" alt="VDD drop after M9 and M10" width="49%">
> </p>
>
> **兩張的顏色刻度不同**，紅色分別從 73.3 和 37.1 mV 開始，要看旁邊的數字。M11 和 bump 我們是到 [04_cts.md](04_cts.md) 才接上的，原則上在這裡就可以畫，只是我們沒有試過。

## VII. 粗略擺放與壅塞
```tcl
set_app_options -name place.coarse.max_density -value <density>
create_placement
report_congestion -rerun_global_router
```
這裡只是粗略擺放，用來確認 floorplan 可不可行，正式的擺放在 03。

工具會把晶片切成很多小格子，叫 **GRC** (Global Routing Cell)，每一格能走的線有上限。需要的線比上限多就是 **overflow**，這個地方就繞不過去。

`max_density` 是一個區域最多可以塞多滿。設低一點 cell 會散開，比較好繞，但是線變長、timing 變差。

| 壅塞集中在哪裡 | 怎麼處理 |
| :--- | :--- |
| Macro 之間的窄縫 | 移動 macro，或加大 keepout |
| 中間一整塊 | 降低 `max_density`，或降低 utilization |
| 某個 module 附近 | 看是不是有很大的 mux 或 crossbar，可能要改 RTL |

> **以 TPU 為例**
>
> 不設定的話工具自己選 0.60，把 cell 全部擠在中間。我們選 **0.35**，代價是線變長約 27% (早期 netlist 量的，只用來比較) :
>
> | `max_density` | Overflow 的 GRC | 估計線長 |
> | :---: | :---: | :---: |
> | 0.60 (自動) | 3.32% | 16.6 M |
> | 0.45 | 0.92% | 19.0 M |
> | **0.35** | **0.42%** | 21.1 M |

## VIII. IR Drop
```tcl
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage <voltage>
```
用粗略擺好的 cell 估計電流，看電源網路夠不夠。**現在發現不夠，加幾條線就好**，等到繞完線才發現，就沒有地方可以加了。

IR drop 分兩種，這裡看的是 static :

| | 怎麼算 | 常見的目標 |
| :--- | :--- | :---: |
| Static | 用平均電流，看電源網路本身夠不夠 | 電壓的 5% 以內 |
| Dynamic | 看很多 cell 同時切換的瞬間 | 電壓的 10% 以內 |

實際的目標以製程和專案的要求為準，可以參考 [PD Blog 的 Power Analysis](https://vlsi-praveen.github.io/pd-blog/09_Power_Analysis.html)。

不夠的時候，看壓降最大的地方在哪裡 :
- **離 pad 最遠的中間** : 加上層的 mesh、加 power pad，或用 bump 供電。
- **某個 macro 附近** : 在那裡多補幾條 strap。
- **每一條 rail 的中段** : strap 太稀疏，pitch 改小。

> [!WARNING]
> 看之前要先確認是哪個溫度。溫度越低漏電越小，IR drop 會漂亮很多，要用**高溫**的 corner 分析。

> **以 TPU 為例**
>
> 125 °C 的結果是 VDD 86.1 mV、VSS 89.5 mV，約 0.8 V 的 11%，遠超過 static 5% 的目標。這是預期中的，因為現在只靠上下 6 顆 core power pad 供電，接上 bump 之後會降到 10 mV 以下。

## IX. 檢查與存檔

| 檢查 | 正常的結果 |
| :--- | :--- |
| `check_io_placement` | `No violation has been found` |
| `check_finfet_grid` | `No violation found` |
| `report_pvt` | 沒有不符的 cell |
| `check_pg_connectivity` | 浮接的線、via、macro 都是 0 |
| `check_pg_missing_vias` | 0，或剩下的都知道原因 |
| `check_pg_drc` | 0，或剩下的都知道原因 |
| 壅塞 | Overflow 只有零星幾個，沒有集中在一處 |

## 附錄 : TPU 專案紀錄
### 電源網路的六段 (`pns.tcl`)
1. **電源腳** : Pad 和 filler 的 `VDDPST`，`connect_pg_net` 不認得，要先自己接。IO 電壓要放在它之後設定。
   ```tcl
   connect_supply_net VDDPST -ports [get_object_name [get_pins -physical_context */VDDPST]]
   connect_pg_net
   set_voltage 1.62 -corners max -object_list VDDPST
   set_voltage 1.98 -corners min -object_list VDDPST
   ```
2. **Ring** : M3/M4, M5/M6, M7/M8 各做一組，設定都一樣。
3. **Core power pad 接到 ring** : 用 `create_pg_macro_conn_pattern`，要先把 `plan.pgroute.treat_pad_as_macro` 設成 `true`。
4. **Strap (M5 ~ M8)** : Pitch 8.064 是 14 個 row 的高度。SRAM 的 VDD 腳很短，**有 53 顆剛好沒碰到**，所以再補 10 條 VDD，x 座標寫死在腳本裡。
5. **Rail (M1, M2)** : SRAM 的範圍要跳過。
6. **Mesh (M9, M10)**。

### 清 PG DRC
Strap 和 rail 碰到 SRAM 邊緣時，會留下放不完整的 via 和小塊金屬。`pg_fix.tcl` 會照 `check_pg_drc` 報的位置找出來，再用 `del` 刪掉 :

| 指令 | 什麼時候跑 | 找到的 via / shape |
| :--- | :--- | :---: |
| `find_strap` | 畫完 strap | 444 / 601 |
| `find_rail1` | 畫完 rail | 970 / 0 |
| `find_rail2` | 刪完上面那次，重跑 DRC | 970 / 2910 |

剩下的 **66,560 個是基準值**，全部是 SRAM 內部的 M4 間距 (每顆 416 個 × 160 顆)，跟電源線無關，signoff DRC 也不會報。之後每次檢查，多出來的才是要處理的。

`check_pg_missing_vias` 的 VDD 會剩 24 個，重疊的面積太小，放不下 via，不影響供電。

### 換了 floorplan 要重做的東西
- `macro_place.txt` 的 SRAM 位置
- `pns.tcl` 補的 10 條 VDD
- [07_dummy_fill.md](07_dummy_fill.md) 的 `fix_feol.py`，還有 [05_route.md](05_route.md) 的 `VDDPST` AP 線

### 其他
- `place_macros.tcl` 開頭的 `unset -nocomplain a` 不能拿掉。同一個 session 裡如果已經有變數叫 `a`，SRAM 會擺不上去，後面的 boundary cell 和 tap cell 也會跟著放錯。
- 電源網路畫好之後，`report_congestion` 會變很慢，先開多執行緒 : `set_host_options -max_cores 8`。

### 存檔

| Block | 做到哪裡 |
| :--- | :--- |
| `die_init` | IO, bump 擺好 |
| `before_pns` | SRAM, boundary, tap cell 擺好 |
| `before_create_straps` | Ring 和 power pad 接好 |
| `before_create_rails` | Strap 畫好，DRC 清乾淨 |
| `pns` | Rail 畫好 |
| `pns_m9m10` | M9, M10 畫好 |
| `design_planning` | Standard cell 粗略擺好 |

整個 02 的腳本在 `src/04_APR/script/02_design_planning.tcl`。
