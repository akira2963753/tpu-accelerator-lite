# Placement
02 的 standard cell 只是粗略擺放，這一步才正式決定每顆 cell 的位置，同時插 buffer、換大小來修 timing。

這時候線還沒有畫，工具是用 cell 的距離去**估計**線的延遲。Clock tree 也還沒有長出來，clock 是 **ideal** 的，所以重點看 setup，hold 要等 04 有了真的 clock 延遲再修。

## I. 擺放在做什麼
擺放要同時顧三件事，而且常常互相衝突 :

| 目標 | 希望 cell 怎麼擺 |
| :--- | :--- |
| Timing | 關鍵路徑上的 cell 越近越好 |
| 壅塞 | 散開一點，留空間給線 |
| 合法 | 對齊 row 和 site，不能重疊 |

工具會先不管合不合法，只求整體的線最短 (**coarse placement**)，再把每顆 cell 移到最近的合法位置 (**legalization**)，中間穿插 timing 的最佳化。這些全部包在一個指令 `place_opt` 裡面 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/place_opt_dark.svg">
  <img src="figs/place_opt.svg" alt="place_opt stages">
</picture>

| 階段 | 做什麼 |
| :--- | :--- |
| `initial_place` | 粗略擺放 |
| `initial_drc` | 一條 net 推太多 cell 的地方，先加 buffer 分開推 |
| `initial_opto` | 換 cell 大小、加 buffer，修 timing |
| `final_place` | 依照 timing 和壅塞再擺一次，並且擺合法 |
| `final_opto` | 最後再修一次 timing |

## II. 跑之前的設定
### Tie Cell
Netlist 裡有些腳固定接 0 或 1。先進製程的 gate 很薄，直接接到電源線上，電源的突波可能會打壞它，所以要透過 **tie cell**，`TIEH` 輸出 1、`TIEL` 輸出 0 :
```tcl
set_lib_cell_purpose -include optimization [get_lib_cells <tie cells>]
set_dont_touch [get_lib_cells <tie cells>] false
set_app_options -name opt.tie_cell.max_fanout -value <n>
```
Library 通常預設不讓工具使用這兩種 cell，所以要先打開，再限制每顆最多推幾個腳。

### 加嚴 Uncertainty
```tcl
set_clock_uncertainty -setup <value> [get_clocks <clock>]
report_clocks -skew
```
Uncertainty 是留給還不知道的東西，越前面不知道的越多，就要留越多 :

| 階段 | 要涵蓋什麼 |
| :--- | :--- |
| 合成 | Jitter、skew、還沒算到的線延遲 |
| Placement | Jitter、skew、之後的 crosstalk |
| CTS 之後 | Jitter 和一點餘裕，skew 已經是真的算出來的 |

繞完線會因為 crosstalk 變差，現在還看不到。所以這裡故意把 uncertainty 調大一點，讓工具先多修一些，之後才有空間。CTS 之後要記得改回來。

> [!NOTE]
> 因為這樣，placement 和 CTS 的 setup slack **不能直接比**，前面是用比較嚴的條件算的。

### 不要動到 IO 的參考時間
```tcl
set_app_options -name ccd.adjust_io_clock_latency -value false
```
**CCD** (Concurrent Clock and Data) 會移動 clock 到達的時間來修 timing。預設它連 IO 的參考時間也會一起改，但那是晶片外面的時間，不應該由工具決定，所以關掉。CCD 的觀念在 [04_cts.md](04_cts.md) 的 II。

> **以 TPU 為例**
>
> ```tcl
> set_voltage 1.62 -corners max -object_list VDDPST
> set_voltage 1.98 -corners min -object_list VDDPST
> report_pvt
>
> source ./script/tcl/add_tie.tcl
> current_scenario Mfunc:max
> set_clock_uncertainty -setup 0.14 [get_clocks clk]
> ```
> SDC 原本是 0.10，加到 0.14，多留 0.04 ns 給 crosstalk。Tie cell 每顆最多推 8 個腳。

## III. 執行 place_opt
```tcl
place_opt

connect_pg_net
save_block -as <library>:<block>.design
save_lib
```
`place_opt` 加了很多新的 buffer 和 tie cell，它們的電源腳還沒有接，所以跑完要**再執行一次 `connect_pg_net`**。

想分段跑可以用 `place_opt -from initial_place -to initial_opto` 這種寫法，中間先檢查再往下。

## IV. 檢查
```tcl
check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_congestion
report_qor -summary
report_timing
```

| 檢查 | 看什麼 | 可以往下的標準 |
| :--- | :--- | :--- |
| `check_legality` | Cell 有沒有重疊、對齊 row | 0 違規 |
| `check_pg_connectivity` | 有沒有浮接 | 0 |
| `report_congestion` | 繞不繞得過去 | 沒有集中在一處的 overflow |
| `report_qor` setup | WNS, TNS | 接近 0 |
| `report_qor` hold | 先不用管 | 只有小小的違反，04 會處理 |
| Net DRC | Max transition, max capacitance | 只剩零星幾條 |

Max transition 和 max capacitance 是 library 對每顆 cell 的限制。超過的話，查表得到的延遲就不可信，**timing 的數字也不能相信**。

> **以 TPU 為例**
>
> | 項目 | 結果 |
> | :--- | :--- |
> | Setup (WNS / 條數) | -0.00 ns / 11 |
> | Hold (WNS / 條數) | -0.03 ns / 274 |
> | Overflow | 0.51% |
> | Max transition / capacitance | 57 條 |

## V. Setup 差很多怎麼辦
如果 WNS 差很多 (例如 clock 週期的 10% 以上)，而且條數很多，通常不是擺放的問題，往下做只會更糟，要回頭看 :

| 原因 | 怎麼確認 | 怎麼處理 |
| :--- | :--- | :--- |
| 合成用錯 corner | 看合成的 report 用哪個 library | 用慢 corner 重新合成 |
| RTL 一個 cycle 做太多事 | 最差的路徑都集中在同一個 module | 切 pipeline |
| 路徑上的 cell 離太遠 | Report 裡線的延遲比 cell 大很多 | 調整 macro 的位置 |
| IO 約束不合理 | 違反的都在 IO 的 path group | 檢查 input / output delay |

先用 `report_timing` 看最差的幾條，分清楚時間是花在**邏輯級數、單顆很慢的 cell、還是很長的線**，才知道是哪一種。

## 附錄 : TPU 專案紀錄
### Legalizer 的設定
```tcl
set_app_options -name place.legalize.enable_advanced_legalizer -value false
set_app_options -name place.legalize.enable_advanced_prerouted_net_check -value false
```
關掉進階的 legalizer，用一般的就擺到 0 違規。

### 不要再接 `refine_placement`
我們試過在 `place_opt` 之後再跑 `refine_placement` 和 `legalize_placement`，壅塞沒有變好，timing 反而變差 (早期 netlist 的數字，只用來比較) :

| | `place_opt` | 再跑 refine |
| :--- | :---: | :---: |
| Setup WNS / 違規數 | -0.47 / 3,885 | -0.54 / 8,150 |
| Hold 違規數 | 1,732 | 2,064 |
| Overflow 的 GRC | 0.18% | 0.18% |

### 可以忽略的訊息

| 訊息 | 原因 |
| :--- | :--- |
| `report_power` 裡 `io_pad` 有 521 mW | 不是真的。Clock tree 還沒長出來，`ipad_clk` 直接推所有 FF，工具把負載當成 1000 pF 來算。04 之後再看功耗 |
| `MV-223` (bump 沒有相關電源腳) | Bump cell 沒有對應的電源腳，不影響擺放 |

`place_opt` 跑完存成 `place_opt`，接好電源存成 `placement`。整個 03 的腳本在 `src/04_APR/script/03_placement.tcl`。
