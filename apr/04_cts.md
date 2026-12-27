# Clock Tree Synthesis (CTS)
前面的 clock 都是 ideal 的，好像同時到達每一顆 FF。實際上一個 clock pad 要推幾萬顆 FF，中間必須插很多級 buffer，這一步就是把這棵樹長出來，再用**真的 clock 延遲**修 setup 和 hold。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/clock_skew_dark.svg">
  <img src="figs/clock_skew.svg" alt="Ideal clock and real clock tree">
</picture>

## I. 好的 Clock Tree 是什麼樣子

| 希望 | 為什麼 |
| :--- | :--- |
| Latency 小 | 經過的 buffer 越多，OCV 的影響越大，也越耗電 |
| 相關的 FF 之間 skew 小 | Skew 會直接吃掉 setup 或 hold 的時間 |
| Transition 快 | Clock edge 太慢，FF 的行為會變得不準 |
| 上升和下降對稱 | 不對稱的話，經過很多級之後 duty cycle 會跑掉 |
| 省電 | Clock 每個 cycle 都在切換，是整顆晶片最耗電的 net 之一 |

注意是**相關的** FF。只看有路徑相連的 FF 之間差多少，叫做 **local skew**；沒有路徑相連的，差再多也沒有關係。這比要求所有 FF 都一樣 (global skew) 容易得多。

## II. Useful Skew
Skew 不一定是壞事。如果一條路徑很慢、下一級很快，可以故意讓中間那顆 FF 的 clock **晚一點到**，把時間從快的那一級借過來 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/useful_skew_dark.svg">
  <img src="figs/useful_skew.svg" alt="Useful skew borrows time from the next path">
</picture>

ICC2 的 **CCD** (Concurrent Clock and Data) 會自動做這件事，一邊調 clock、一邊調資料路徑。代價是 :
- Skew 的數字會變大，所以打開之後**看 timing 有沒有過就好，不用追求 skew 小**。
- Hold 會比較難修，因為 clock 被拉開了。

## III. 跑之前的設定
### 可以用哪些 Cell
```tcl
set_lib_cell_purpose -exclude cts [get_lib_cells]
set_lib_cell_purpose -include cts <clock cells>
set_lib_cell_purpose -include hold <hold cells>
```
先禁止全部，再只開放我們選的 :

| 用途 | 選什麼 | 為什麼 |
| :--- | :--- | :--- |
| Clock tree | Clock 專用的 buffer 和 inverter，中到大的 drive strength | 上升和下降比較對稱。太小推不動，太大又耗電 |
| 修 hold | Delay cell 和小的 buffer | 用來把太快的路徑變慢 |

### 限制與 Uncertainty
```tcl
mark_clock_trees

set_clock_uncertainty <value> -setup [all_clocks]      ;# 每個 scenario 都要設
set_clock_uncertainty <value> -hold [all_clocks]
set_max_transition <value> -clock_path [get_clocks] -corners [all_corners]

remove_ideal_network -all
```
- Uncertainty 要**調回小的值**，因為 skew 之後是真的算出來的，再留就重複扣了。
- `remove_ideal_network` 把 clock 的 ideal 設定拿掉，留著的話工具不會去長 clock tree。SDC 如果已經清乾淨，這行就是保險。

### CCD 與 CRPR
```tcl
set_app_options -name time.remove_clock_reconvergence_pessimism -value true
set_app_options -name clock_opt.flow.enable_ccd -value true
set_app_options -name cts.compile.enable_local_skew -value true
set_app_options -name cts.optimize.enable_local_skew -value true
set_app_options -name clock_opt.hold_effort -value high
```
- **第一行是 CRPR** (Clock Reconvergence Pessimism Removal) : 兩顆 FF 的 clock 前半段常常走**同一條路**，但是 [00_prepare.md](00_prepare.md) 的 IV 設的 derate 會把這一段同時當成快的和慢的，實際上不可能發生。打開之後，工具會把共同路徑上多扣的部分還回來。例如共同的那段是 0.20 ns，capture 那邊乘 0.95，就多扣了 0.01 ns。
- **第二行是 CCD**，也就是上面的 useful skew。
- **第三、四行**只管 local skew，不要求整顆晶片都一樣。
- **最後一行**讓工具多花一點力氣修 hold。

> **以 TPU 為例**
>
> | 設定 | 值 |
> | :--- | :--- |
> | Clock cell | `CKND4` ~ `CKND16`, `CKBD2` ~ `CKBD16` |
> | Hold cell | `DEL025`, `DEL050`, `DEL075`, `BUFFD2` |
> | Uncertainty | Setup 0.14 改回 0.10，hold 0.01 ns |
> | Clock 的 max transition | 0.10 ns |
>
> 設定在 `cts_setup.tcl` 和 `cts_app_options.tcl`。

## IV. 輸出路徑
晶片內部的路徑，兩端的 FF 都在同一棵 clock tree 上，latency 會互相抵消。但是**輸出路徑的終點在晶片外面**，沒有真的 FF，所以工具會給 IO port 一個**參考 latency**，代表外面那顆 FF 的 clock，CTS 之後通常是所有 clock 終點的中位數。

輸出 FF 的 clock 比這個參考**早**，留給輸出的時間就多；比它**晚**，時間就少。

> [!NOTE]
> 這等於假設外面的 clock 也晚了差不多的時間。如果外面直接用進晶片之前的 clock 來取樣，整段 latency 都會被扣掉，要在 SDC 裡另外設定。

輸出 pad 自己又很慢，常常會放不下。解法有兩個 :
- **RTL** : 讓 FF 直接推 pad，中間不要有邏輯。
- **CTS** : 讓推 pad 的那幾顆 FF **早一點收到 clock** :

```tcl
set_clock_balance_points -clock <clock> -balance_points <輸出 FF 的 clock pin> -corners <corner> -delay <value>
```
`-delay` 是正的，代表 clock 要早到。代價是這些 FF 的**前一級**時間會變短，所以前一級的邏輯也要很少。

> **以 TPU 為例**
>
> 輸出 pad 約 0.6 ns，加上 output delay 0.4 和 uncertainty 0.1，一個 cycle (1.0 ns) 放不下 :
>
> <picture>
>   <source media="(prefers-color-scheme: dark)" srcset="figs/output_clock_dark.svg">
>   <img src="figs/output_clock.svg" alt="Why the output flip-flops need an earlier clock">
> </picture>
>
> 我們在 RTL 加了 `IO_REG.sv`，讓 FF 直接推 pad，再讓那 8 顆 FF 的 clock 早到 :
> ```tcl
> set out_ck [get_pins -of_objects [get_cells u_IO_REG_pad_*_reg*] -filter name==CP]
> set_clock_balance_points -clock clk -balance_points $out_ck -corners max -delay 0.07
> set_clock_balance_points -clock clk -balance_points $out_ck -corners min -delay 0.05
> ```
> 只加 0.07 是因為 `place_opt` 的 CCD 已經先給了 0.19 ~ 0.25 ns，這裡是再往上加的。

## V. 執行 clock_opt
```tcl
clock_opt -to build_clock
save_block -as <library>:<block>.design

clock_opt -from route_clock -to final_opto
save_block -as <library>:<block>.design
```
直接打 `clock_opt` 會一次跑完。建議拆成兩段，樹剛長好的時候先看 latency 和 skew，不對的話可以馬上重來，不用等後面的最佳化跑完 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/clock_opt_dark.svg">
  <img src="figs/clock_opt.svg" alt="clock_opt stages">
</picture>

- **`build_clock`** : 長出 clock tree，這時候 hold 會有很多違反，是正常的。
- **`route_clock`** : 先繞 clock 的線，讓它優先用到好的位置。
- **`final_opto`** : 用真的 clock 延遲修 setup 和 hold。

## VI. 檢查
```tcl
connect_pg_net
check_legality
check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
report_qor -summary
report_clock_qor
```
又加了新的 cell，所以跟 03 一樣要重接電源。

| 檢查 | 可以往下的標準 |
| :--- | :--- |
| Setup, hold | 只剩很小的違反，05 的 `route_opt` 會修 |
| Latency | 跟 clock 週期相比不要太誇張 |
| `check_legality` | 通過 |
| 浮接 | 0 |

常見的問題 :

| 看到什麼 | 可能的原因 |
| :--- | :--- |
| Latency 特別大 | Clock pad 太遠，或可以用的 clock cell 太小 |
| 某一條路徑特別差 | 有一條很長的線中間沒有 buffer，要自己插 |
| Hold 違反非常多 | Skew 太大，或 hold 用的 cell 沒有開放 |
| 輸出路徑全部違反 | 見 IV |

線的電阻和電容都跟長度成正比，所以沒有 buffer 的線，延遲大約跟**長度的平方**成正比。中間插 buffer 切成幾段，總延遲反而會變小。可以用這個指令，每隔一段距離插一顆 :
```tcl
add_buffer_on_route <net> <buffer> -repeater_distance <um> -first_distance <um> \
    -snap_to_sites -respect_blockages -only_global_routed_nets
```

> **以 TPU 為例**
>
> | 項目 | 結果 |
> | :--- | :--- |
> | Setup (WNS / TNS / 條數) | -0.02 / -0.10 / 60 |
> | Hold (WNS / TNS / 條數) | -0.01 / -0.05 / 25 |
> | Latency / skew (max corner) | 0.77 / 0.30 ns |
>
> Skew 0.30 ns 看起來很大，是因為開了 CCD，工具故意拉開的。

## 附錄 : TPU 專案紀錄
### Reset 也要考慮 clock 提早
原本 `rst_n` 從 pad 直接推約 6 萬顆 FF，輸出 FF 的 clock 一提早，reset 就來不及到。兩個條件互相衝突，調 clock 解不掉，最後是在 RTL 加 **reset synchronizer**，pad 只推 2 顆 FF。

### 跑之前可以忽略的訊息
`check_design -checks pre_clock_tree_stage` 會看到這些，都跟 SRAM 有關 :

| 訊息 | 原因 |
| :--- | :--- |
| `MV-050`, `CTS-901` | SRAM 訊號腳對應的電源是 macro 內部的 `VDD_i`，外面沒有這條 net |
| `TCK-001` | 沒有約束的終點，看過的都是 SRAM 接固定值的腳 |

### 跑的時候
- 跑到一半 setup 的 cost 可能會突然跳到幾百，下一個階段就會降回來，不用停。
- 跑完不要再接 `synthesize_clock_trees -postroute`，試過 setup 和 hold 都會變差。
- 遇過 500 µm 沒有 buffer 的線，差到 -0.32 ns，每 168 µm 插一顆 `BUFFD8` 解決。

### M2 Rail 改細
Cell 擺好之後跑 `check_pg_drc`，會多出二十幾萬個 M2 間距的錯誤。原因是 M2 rail 寬 0.09 µm，被規則當成**寬金屬**，跟旁邊要留比較大的間距，但 cell 裡面的 M2 (大部分是 FF) 離它太近。改成 0.064 µm 就適用一般的間距 :
```tcl
set rail [get_shapes -of_objects [get_nets {VDD VSS}] -filter {layer_name==M2 && shape_type==path && width==0.09}]
set_attribute -quiet $rail width 0.064
```
改細之後 SRAM 旁邊的 rail 端點會露出小塊的 VIA1 和 M2，`m2_rail.tcl` 會一起清掉。最後 `check_pg_drc` 要回到基準值 **66,560**。

### Bump 接上電源 (`pg_bump.tcl`)
02 的電源網路只畫到 M10，這裡補最上面的兩層。觀念在 [02_design_planning.md](02_design_planning.md) 的 VI。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/pg_layers_dark.svg">
  <img src="figs/pg_layers.svg" alt="TPU power network by layer">
</picture>

1. **畫 M11 strap** : 直向，寬 4、pitch 16.128，用 via 接到 M10。
2. **分配 bump** : 75 顆空的 bump 照棋盤格輪流給 VDD (35 顆) 和 VSS (36 顆)。`0_0`, `0_10`, `1_10`, `10_10` 下面沒有 M11，不接。
3. **打 via** : 用 `create_pg_vias` 從 M11 接到 AP 層的 bump。
4. **清掉多餘的 via** : bump 是八角形，但是 via 照正方形的範圍打，四個角落的 via 碰不到 bump，會違反 `AP.S.1`。
5. **刪掉浮接的 strap** : 最右邊那條 VDD (x = 1578.552) 下面沒有 M10、上面也沒有 bump。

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

> [!WARNING]
> **供電點不會存在 block 裡。** 關掉再重開 block 之後，直接跑會得到約 90 mV 的假結果，要重新執行 `set_bump_supply`。設定前要先 `remove_virtual_pads -all`，不然舊的還在，會報 `PNA-502`。

### 存檔

| Block | 做到哪裡 |
| :--- | :--- |
| `cts_bld` | Clock tree 剛長好 |
| `cts_opt` | `clock_opt` 全部跑完 |
| `cts` | 重接電源、檢查過 |
| `cts_m2` | M2 rail 改細 |
| `cts_pg` | Bump 接上電源，**05 從這裡開始** |

整個 04 的腳本在 `src/04_APR/script/04_cts.tcl`。
