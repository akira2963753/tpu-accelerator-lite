# Placement
02 的 standard cell 只是粗略擺放，這一步才正式把每顆 cell 放到合法的位置，同時插 buffer、換大小來修 timing。主角只有一個指令 `place_opt`，其他都是跑之前的設定和跑完的檢查。

這時候 clock tree 還沒有長出來，clock 是 **ideal** 的，到每顆 FF 的延遲都是估計值，所以重點看 setup，hold 留到 04 再修。

## I. 跑之前的設定
### 重新設定 IO 電壓
```tcl
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
report_pvt
```
`report_pvt` 沒有不符才繼續，不然 pad 的延遲會算錯。

### Tie Cell
```tcl
source ./script/tcl/add_tie.tcl
```
```tcl
# add_tie.tcl
set TIE_LIB_CELL_PATTERN_LIST "*/TIEHBWP20P90 */TIELBWP20P90"
set_lib_cell_purpose -include optimization [get_lib_cells $TIE_LIB_CELL_PATTERN_LIST]
set_dont_touch [get_lib_cells $TIE_LIB_CELL_PATTERN_LIST] false
set_app_options -name opt.tie_cell.max_fanout -value 8
```
Netlist 裡固定接 0 或 1 的腳不能直接接到電源線上，要透過 tie cell。`TIEH` 輸出 1、`TIEL` 輸出 0。Library 預設不讓工具使用這兩種 cell，所以要先打開，再限制每顆最多推 8 個腳。

### Legalizer 與 CCD
```tcl
set_app_options -name place.legalize.enable_advanced_legalizer -value false
set_app_options -name place.legalize.enable_advanced_prerouted_net_check -value false
set_app_options -name ccd.adjust_io_clock_latency -value false
```
- 前兩行關掉進階的 legalizer，用一般的就擺到 0 違規。
- **`ccd.adjust_io_clock_latency`** : CCD (Concurrent Clock and Data) 會移動 clock 到達的時間來修 timing。預設它連 IO 的參考時間也會一起改，那是晶片外面的時間，不應該由工具決定，所以關掉。

### 加嚴 Uncertainty
```tcl
current_scenario Mfunc:max
set_clock_uncertainty -setup 0.14 [get_clocks clk]
report_clocks -skew
```
SDC 原本是 0.10，這裡故意加到 0.14。現在的線都是估計的，還沒有算到 05 繞線後的 crosstalk，多留 0.04 ns，後面才有空間。04 的 `cts_setup.tcl` 會改回 0.10。

> [!NOTE]
> 所以 03 和 04 的 setup slack **不能直接比**，03 是用比較嚴的條件算的。

## II. place_opt
```tcl
place_opt

save_block
save_block -as CHIP:place_opt.design
save_lib
```
一個指令會依序跑完五個階段 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/place_opt_dark.svg">
  <img src="figs/place_opt.svg" alt="place_opt stages">
</picture>

想分段跑可以用 `place_opt -from initial_place -to initial_opto` 這種寫法，中間先檢查再往下。

> [!WARNING]
> **不要再接 `refine_placement`**
>
> 我們試過在 `place_opt` 之後再跑 `refine_placement` 和 `legalize_placement`，壅塞沒有變好，timing 反而變差 :
>
> | | `place_opt` | 再跑 refine |
> | :--- | :---: | :---: |
> | Setup WNS / 違規數 | -0.47 / 3,885 | -0.54 / 8,150 |
> | Hold 違規數 | 1,732 | 2,064 |
> | Overflow 的 GRC | 0.18% | 0.18% |
>
> 這是早期 netlist 的數字，只用來比較兩種做法。

## III. 重接電源
```tcl
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
```
`place_opt` 加了很多新的 buffer 和 tie cell，它們的電源腳還沒有接，所以要重跑一次 `connect_pg_net`。跑完 IO 電壓會被清掉，後面兩行一定要跟著下。

## IV. 檢查與存檔
```tcl
check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_congestion
report_qor -summary
report_timing > ./rpt_icc2/place_timing.rpt
report_power

save_block
save_block -as CHIP:placement.design
save_lib
```

| 檢查 | 看什麼 | 這次的結果 |
| :--- | :--- | :--- |
| `check_legality` | Cell 有沒有重疊、對齊 row | 0 違規 |
| `check_pg_connectivity` | 有沒有浮接 | 0 |
| `report_congestion` | 繞不繞得過去 | Overflow 0.51% |
| `report_qor` setup | WNS 接近 0 就可以往下 | -0.00 ns，11 條 |
| `report_qor` hold | 不用修，04 會處理 | -0.03 ns，274 條 |
| Net DRC | Max transition, max capacitance | 57 條 |

### Setup 差很多怎麼辦
如果 WNS 比 -0.1 ns 還差，而且條數很多，通常不是擺放的問題，往下做只會更糟，要回頭看 :

| 原因 | 怎麼確認 |
| :--- | :--- |
| 合成用錯 corner | DC 的 `target_library` 只能放 ss。我們曾經把 ff 排在第一個，合成過了，到這裡大量違反 |
| RTL 一個 cycle 做太多事 | 看最差的路徑是不是都集中在同一個 module，要切 pipeline |
| IO 約束不合理 | 看違反的是不是都在 `IN`, `OUT` 這兩組 path group |

### 可以忽略的訊息

| 訊息 | 原因 |
| :--- | :--- |
| `report_power` 裡 `io_pad` 有 521 mW | 不是真的。Clock tree 還沒長出來，`ipad_clk` 直接推所有 FF，工具把負載當成 1000 pF 來算。04 之後再看功耗 |
| `MV-223` (bump 沒有相關電源腳) | Bump cell 沒有對應的電源腳，不影響擺放 |

整個 03 的腳本在 `src/04_APR/script/03_placement.tcl`。
