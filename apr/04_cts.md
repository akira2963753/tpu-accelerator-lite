# Clock Tree Synthesis (CTS)
前面的 clock 都是 ideal 的，好像同時到達每一顆 FF。實際上一個 clock pad 要推幾萬顆 FF，中間必須插很多級 buffer，這一步就是把這棵樹長出來，再用**真的 clock 延遲**修 setup 和 hold。

長完之後還有兩件跟電源有關的事 : 把 M2 rail 改細，還有把空的 bump 接上電源。

| 名詞 | 意思 |
| :--- | :--- |
| Latency | Clock 從源頭走到 FF 要多久 |
| Skew | 不同 FF 之間 latency 的差 |
| Useful skew | 故意讓某些 FF 的 clock 早到或晚到，把時間借給比較慢的路徑 |

## I. 跑之前的檢查
```tcl
report_clocks -skew
check_design -checks pre_clock_tree_stage
```
會看到這些訊息，都跟 SRAM 有關，可以忽略 :

| 訊息 | 原因 |
| :--- | :--- |
| `MV-050`, `CTS-901` | SRAM 訊號腳對應的電源是 macro 內部的 `VDD_i`，外面沒有這條 net |
| `TCK-001` | 沒有約束的終點，看過的都是 SRAM 接固定值的腳 |

## II. CTS 設定
```tcl
source ./script/tcl/cts_setup.tcl
source ./script/tcl/cts_app_options.tcl
remove_ideal_network -all
```
`remove_ideal_network` 把 clock 的 ideal 設定拿掉，沒有這行工具不會去長 clock tree。

### `cts_setup.tcl` : 可以用哪些 cell
```tcl
set_lib_cell_purpose -exclude cts [get_lib_cells]
set_lib_cell_purpose -include cts $CTS_CELLS
set_lib_cell_purpose -include hold $HOLD_CELLS
```
先禁止全部，再只開放我們選的 :

| 用途 | Cell | 說明 |
| :--- | :--- | :--- |
| Clock tree | `CKND4` ~ `CKND16`, `CKBD2` ~ `CKBD16` | Clock 專用的 inverter 和 buffer，上升和下降時間比較對稱 |
| 修 hold | `DEL025`, `DEL050`, `DEL075`, `BUFFD2` | Delay cell 和小的 buffer，用來把太快的路徑變慢 |

同一個檔案也設定限制 :
```tcl
mark_clock_trees

foreach_in_collection scen [all_scenarios] {
    current_scenario $scen
    set_clock_uncertainty 0.1 -setup [all_clocks]
    set_clock_uncertainty 0.01 -hold [all_clocks]
}
current_scenario Mfunc:max

set_max_transition 0.1 -clock_path [get_clocks] -corners [all_corners]
```
Uncertainty 從 03 的 0.14 改回 0.10。Skew 已經是真的算出來的，剩下的 0.10 是留給 jitter 和餘裕。

### `cts_app_options.tcl` : CCD
```tcl
set_app_options -name time.remove_clock_reconvergence_pessimism -value true
set_app_options -name clock_opt.flow.enable_ccd -value true
set_app_options -name cts.compile.enable_local_skew -value true
set_app_options -name cts.optimize.enable_local_skew -value true
set_app_options -name clock_opt.hold_effort -value high
```
- **CRPR** (第一行) : 兩顆 FF 的 clock 有一段走同一條路，那一段不可能同時又快又慢，把這個多算的悲觀拿掉。
- **`enable_ccd`** : 打開 useful skew。1 GHz 的關鍵路徑很多，不借時間很難過，代價是 skew 會變大。
- **`enable_local_skew`** : 只管有路徑相連的 FF 之間的 skew，不追求全部的 FF 都一樣。

## III. 輸出 FF 的 Clock 要早一點
輸出 pad 自己就要約 0.6 ns，再加上 output delay 0.4 和 uncertainty 0.1，一個 cycle 放不下。解法是讓推 pad 的那 8 顆 FF **早一點收到 clock** :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/output_clock_dark.svg">
  <img src="figs/output_clock.svg" alt="Why the output flip-flops need an earlier clock">
</picture>

```tcl
set out_ck [get_pins -of_objects [get_cells u_IO_REG_pad_*_reg*] -filter name==CP]
set_clock_balance_points -clock clk -balance_points $out_ck -corners max -delay 0.07
set_clock_balance_points -clock clk -balance_points $out_ck -corners min -delay 0.05
```
- `-delay` 是正的代表 clock **早到**。
- 只加 0.07 是因為 `place_opt` 的 CCD 已經先給了 0.19 ~ 0.25 ns，這裡是再往上加的。
- 代價是輸出 FF 前一級的時間會變短，所以這一級的邏輯要很少。我們在 `IO_REG.sv` 讓 FF 直接推 pad，就是為了這個。

> [!WARNING]
> **Reset 不能直接從 pad 推到全部的 FF**
>
> 原本 `rst_n` 從 pad 直接推約 6 萬顆 FF，輸出 FF 的 clock 一提早，reset 就來不及到。兩個條件互相衝突，調 clock 解不掉，最後是在 RTL 加 **reset synchronizer**，pad 只推 2 顆 FF。

跟 03 一樣，IO 的參考時間不能讓工具改 :
```tcl
set_app_options -name ccd.adjust_io_clock_latency -value false
set_app_options -name ccd.timing_effort -value high
```

## IV. clock_opt
```tcl
clock_opt -to build_clock
save_block -as CHIP:cts_bld.design

clock_opt -from route_clock -to final_opto
save_block -as CHIP:cts_opt.design
```
直接打 `clock_opt` 會一次跑完，這裡故意拆成兩段。樹剛長好的時候先看 latency 和 skew，不對的話可以馬上重來，不用等後面的最佳化跑完 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/clock_opt_dark.svg">
  <img src="figs/clock_opt.svg" alt="clock_opt stages">
</picture>

- **`build_clock`** : 長出 clock tree，這時候 hold 會有上千條違反，是正常的。
- **`route_clock`** : 先繞 clock 的線，讓它優先用到好的位置。
- **`final_opto`** : 用真的 clock 延遲修 setup 和 hold。

> [!NOTE]
> - 跑到一半 setup 的 cost 可能會突然跳到幾百，下一個階段就會降回來，不用停。
> - 跑完不要再接 `synthesize_clock_trees -postroute`，試過 setup 和 hold 都會變差。

## V. 檢查
```tcl
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST

check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_qor -summary
report_clock_qor
```
又加了新的 cell，所以跟 03 一樣要重接電源。

| 檢查 | 這次的結果 |
| :--- | :--- |
| Setup (WNS / TNS / 條數) | -0.02 / -0.10 / 60 |
| Hold (WNS / TNS / 條數) | -0.01 / -0.05 / 25 |
| Latency / Skew (max corner) | 0.77 / 0.30 ns |
| `check_legality` | 通過 |
| 浮接 | 0 |

剩下的違反都只有 0.02 ns 以內，留給 05 的 `route_opt` 修。Skew 0.30 ns 看起來很大，是因為開了 CCD，工具故意拉開的，**看 timing 有沒有過就好，不用追求 skew 小**。

如果是單獨一條路徑特別差，先看是不是有一條很長的線中間沒有 buffer。我們遇過 500 µm 沒有 buffer，差到 -0.32 ns，可以自己插 :
```tcl
add_buffer_on_route $net N16ADFP_StdCell/BUFFD8BWP16P90LVT -repeater_distance 168 \
    -first_distance 168 -snap_to_sites -respect_blockages -only_global_routed_nets
```

## VI. M2 Rail 改細
```tcl
source ./script/tcl/m2_rail.tcl
save_block -as CHIP:cts_m2.design
```
Cell 擺好之後跑 `check_pg_drc`，會多出二十幾萬個 M2 間距的錯誤。原因是 M2 rail 寬 0.09 µm，被規則當成**寬金屬**，跟旁邊要留比較大的間距，但 cell 裡面的 M2 (大部分是 FF) 離它太近。

把 rail 改成 0.064 µm，就適用一般的間距 :
```tcl
set rail [get_shapes -of_objects [get_nets {VDD VSS}] -filter {layer_name==M2 && shape_type==path && width==0.09}]
set_attribute -quiet $rail width 0.064
```
改細之後 SRAM 旁邊的 rail 端點會露出小塊的 VIA1 和 M2，腳本用 02 的 `find_rail2`, `del` 清掉。最後 `check_pg_drc` 要回到基準值 **66,560**。

## VII. Bump 接上電源
```tcl
source ./script/tcl/pg_bump.tcl
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
save_block -as CHIP:cts_pg.design
```
02 的電源網路只畫到 M10，bump 還沒有接上，這裡補最上面的兩層 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/pg_layers_dark.svg">
  <img src="figs/pg_layers.svg" alt="Power network by layer">
</picture>

`pg_bump.tcl` 做的事 :
1. **畫 M11 strap** : 直向，寬 4、pitch 16.128，延伸到最外圈的 ring，用 via 接到 M10。
2. **分配 bump** : 75 顆空的 bump 照棋盤格輪流給 VDD 和 VSS，兩種電源才會平均分布在整顆晶片。接到 VDD 35 顆、VSS 36 顆。
3. **打 via** : 用 `create_pg_vias` 從 M11 接到 AP 層的 bump。
4. **清掉多餘的 via** : bump 是八角形，但是 via 照正方形的範圍打，四個角落的 via 碰不到 bump，會違反 `AP.S.1`，要刪掉。
5. **刪掉浮接的 strap** : 最右邊那條 VDD (x = 1578.552) 下面沒有 M10、上面也沒有 bump。

`0_0`, `0_10`, `1_10`, `10_10` 這 4 顆在最外側，下面沒有 M11，所以不接。

> [!WARNING]
> 第 5 步是把 `check_pg_connectivity` 回報的東西**全部刪掉**。現在剛好只有那一條，如果改過電源網路，要先看清楚回報了什麼再刪。

### 重看 IR Drop
```tcl
current_scenario Mfunc:max
remove_virtual_pads -all
set_bump_supply VDD $vdd_bump
set_bump_supply VSS $vss_bump
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage 0.8
remove_virtual_pads -all
```
`set_bump_supply` 是 `pg_bump.tcl` 裡的 proc，告訴工具電從每顆 bump 的中心進來。

| 供電方式 | VDD | VSS |
| :--- | :---: | :---: |
| 只有 6 顆 core power pad (02) | 86.1 mV | 89.5 mV |
| **加上 71 顆 bump** | **6.0 mV** | **7.6 mV** |

電可以直接從正上方進來，不用再從晶片邊緣走到中間，所以差很多。這也是 flip chip 的好處。

> [!WARNING]
> **供電點不會存在 block 裡**
>
> 關掉再重開 block 之後，供電點就不見了，直接跑會得到約 90 mV 的假結果，要重新執行 `set_bump_supply`。而且設定前要先 `remove_virtual_pads -all`，舊的還在會報 `PNA-502`。

## VIII. 存檔
| Block | 做到哪裡 |
| :--- | :--- |
| `cts_bld` | Clock tree 剛長好 |
| `cts_opt` | `clock_opt` 全部跑完 |
| `cts` | 重接電源、檢查過 |
| `cts_m2` | M2 rail 改細 |
| `cts_pg` | Bump 接上電源，**05 從這裡開始** |

整個 04 的腳本在 `src/04_APR/script/04_cts.tcl`。
