# Route
前面的訊號線都是估計的，這一步才把每一條線真的畫出來，再用**真實的線**重新算 timing。繞完之後 timing 會變差很多，所以大部分的工作是反覆跑 `route_opt`，最後剩下的幾個再手動修。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/route_steps_dark.svg">
  <img src="figs/route_steps.svg" alt="Routing steps">
</picture>

要同時做到四件事才算完成 :

| 項目 | 意思 |
| :--- | :--- |
| Setup, hold | 0 條違反 |
| Routing DRC | 線寬、間距、short、open 都沒有錯 |
| Antenna | 沒有太長的線直接接到 gate |
| LVS | 沒有 short、open、浮接 |

## I. 繞線是怎麼做的
幾十萬條線不可能一次就決定所有的細節，所以 router 分成三個階段，由粗到細 :

| 階段 | 做什麼 |
| :--- | :--- |
| Global route | 把晶片切成小格子 (GRC)，決定每條線經過哪些格子 |
| Track assignment | 決定每條線走哪一條 track |
| Detail route | 畫出真正的線和 via，再修 DRC |

### 為什麼繞完 timing 會變差
主要是因為 **crosstalk**。兩條線靠得很近時，中間會有耦合電容，旁邊的線 (aggressor) 在切換時，會影響自己這條 (victim) :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/crosstalk_dark.svg">
  <img src="figs/crosstalk.svg" alt="Crosstalk slows down a victim net">
</picture>

- 兩條**往相反方向**切換 : victim 變慢，傷害 setup。
- 兩條**往同方向**切換 : victim 變快，傷害 hold。

上面說的是資料的線。如果被影響的是終點 FF 的 clock，結果會相反。

線真的畫出來才知道誰在誰旁邊，03, 04 都還看不到，所以 03 才要先多留一點 uncertainty。想看更多可以參考 [Crosstalk delay](https://blogs.cuit.columbia.edu/p/crosstalk_delay/)。

## II. 跑之前的設定
```tcl
report_clocks -skew
set_ignored_layers -max_routing_layer <layer>
check_routability

set_app_options -name time.si_enable_analysis -value true
source <antenna rule>
```
- **`report_clocks -skew`** : 確認 uncertainty 是 CTS 之後的值，不是 placement 那個比較大的。
- **`-max_routing_layer`** : 最上面的金屬如果已經拿去當電源 strap，就不要讓訊號走上去。
- **`check_routability`** : 先檢查有沒有 cell 重疊、pin 被擋住這類一定繞不過的問題。
- **`si_enable_analysis`** : 打開 crosstalk 分析，不開的話 timing 會太樂觀。
- **Antenna rule** : 如果不在 technology file 裡，**要自己讀進來**，不然工具不會檢查，到 signoff 才會發現。

還有一種要先處理的是 pad 到 bump 的線。它走最上面的 AP 層，寬度也不一樣，要先鎖住，不能給一般的 router 繞 :
```tcl
set_attribute <bump nets> physical_status locked
```

> **以 TPU 為例**
>
> M11 已經拿去當電源 strap，所以訊號最高只能走到 M10。訊號 bump 的 net 有 26 條。

## III. route_auto
```tcl
route_auto
report_qor -summary
check_routes
```
一個指令會依序跑完上面的三個階段。跑完 setup 違反會突然變很多，**這是正常的**，留給後面的 `route_opt` 修。

這時候要看的是 **DRC 的數量**。剩幾百個可以靠後面清掉，剩幾萬個就代表太擠，要回到 floorplan 或 placement 處理。

## IV. 訊號 Bump (RDL)
**RDL** (Redistribution Layer) 就是最上層金屬上，從 pad 拉到 bump 的線。Flip chip 才需要這一步 :
```tcl
create_routing_rule <rule> -widths {<layer> <width>}
set_routing_rule -rule <rule> $bump_net
set_attribute $bump_net physical_status unrestricted
route_rdl_flip_chip -layers <layer> -nets $bump_net
set_attribute $bump_net physical_status locked
```
先解鎖，畫完再鎖回去。

電源的 bump 也要記得接，尤其是 **IO 的高電壓電源**。漏掉的話整顆晶片的 IO 都沒有電，用 `check_pg_connectivity -nets <IO 電源>` 確認。

## V. route_opt
```tcl
set_app_options -name route_opt.flow.enable_ccd -value true
route_opt

route_detail -incremental true -initial_drc_from_input true
route_opt
...
```

| 指令 | 修什麼 |
| :--- | :--- |
| `route_opt` | Timing，會換 cell 大小、加 buffer、移動 clock |
| `route_detail -incremental` | DRC 和 antenna，只重繞有問題的地方 |

兩個會互相影響 : 修 timing 會多出新的 DRC，修 DRC 會改變線的延遲，所以要**輪流跑好幾輪**。前兩三輪進步最多，之後就會停住，這時候不要再重複跑，要換方法 :

| 停在哪裡 | 可以試 |
| :--- | :--- |
| 只剩幾條不到 1 ps 的違反 | 跑的時候暫時把 uncertainty 調大一點點，讓工具多修一些，**跑完改回來再看結果** |
| 只剩 IO 的路徑 | 用 `ccd.targeted_ccd_path_groups` 指定，讓 CCD 專門處理 |
| 同一種 DRC 一直在 | 在錯誤的位置放 routing blockage，逼線換到別條 track |
| 某條 net 一直差很多 | 手動 ECO，見 VI |

> **以 TPU 為例**
>
> | Block | Setup (WNS / 條數) | Hold (WNS / 條數) | DRC | Antenna |
> | :--- | :---: | :---: | :---: | :---: |
> | `rt_auto` | -0.33 / 3,322 | -0.09 / 1,905 | 323 | 52 |
> | `ropt2` | -0.03 / 146 | -0.01 / 36 | - | 4 |
> | `ropt3` | -0.01 / 32 | -0.01 / 16 | 90 | 4 |
> | `ropt5` | -0.00 / 24 | -0.01 / 16 | 89 | 0 |
> | `ropt6` | -0.01 / 9 | -0.00 / 2 | 3 | 0 |
> | `ropt8` | -1.6 ps / 2 | 0 | 1 | 0 |
> | **`route`** (手動 ECO 後) | **0** | **0** | **0** | **0** |
>
> CTS 之後 setup 只有 60 條違反，一繞完就變成 3,322 條。到 `ropt5` 停住，後面換了方法才繼續往下。

## VI. 手動 ECO
剩下的幾個每次都不一樣，要自己看報告修。**ECO** (Engineering Change Order) 的重點是只改一小部分，其他都不動，才不會修好這裡、弄壞那裡。

### 基本的流程
```tcl
# 1. 修改
size_cell <cell> <新的 lib cell>
add_buffer -lib_cell <buffer> <pin>

# 2. 擺到合法的位置，只動新的 cell
place_eco_cells -cells <改過的 cell> -legalize_only -legalize_mode minimum_physical_impact
connect_pg_net

# 3. 只重繞有變的線
route_eco -reuse_existing_global_route true

# 4. 重新檢查
check_routes
update_timing -full
report_qor -summary
```

### 該用哪一招
由上往下試，越上面對其他地方的影響越小 :

| 問題 | 做法 | 影響 |
| :--- | :--- | :--- |
| Setup | 把路徑上最慢的 cell 換成 LVT | 外框一樣，不用重擺重繞 |
| Setup | 換成更大的 drive strength | 可能要移動旁邊的 cell |
| Setup，線很長 | 中間加 buffer | 要重繞 |
| Hold | 在終點前加 buffer 或 delay cell | 要重繞，也會吃掉 setup |
| Max transition / capacitance | 在推不動的 cell 旁邊加 buffer | 要重繞 |
| Antenna | 切斷長線，見下面 | 要重繞 |

前兩招都是把 cell 換成同一種邏輯的另一個版本 :

| | 選擇 | 換成更快的代價 |
| :--- | :--- | :--- |
| VT (臨界電壓) | HVT → SVT → LVT，越來越快 | Leakage 變大 |
| Drive strength | D1, D2, D4, D8 ... | 面積變大，前一級的負載也變大 |

換 VT 通常不會改變 cell 的外框和 pin 位置，擺放和繞線都不用動，所以**越到後期越常用這一招**。

> **以 TPU 為例**
>
> Cell 名稱就看得出版本。`BUFFD8BWP16P90LVT` 是 : buffer、drive strength 8、16 nm 通道、gate pitch 90 nm、LVT。名稱後面沒有 `LVT` 的就是 SVT。

### Antenna
製造的時候金屬是一層一層做上去的，過程中的電漿會讓金屬線累積電荷。線很長、又只接到 gate 時，電荷沒有地方去，就會從 gate 很薄的氧化層穿過去，把它打壞，這叫 [antenna effect](https://en.wikipedia.org/wiki/Antenna_effect)。

規則看的是**金屬面積 ÷ gate 面積**，比例太大就違反。修法有三種 :

| 方法 | 原理 |
| :--- | :--- |
| 跳到上層金屬 | 在靠近 gate 的地方換到上層，做下層的時候，長的那段還沒有接到 gate |
| 加 antenna diode | 給電荷一條路流掉 |
| 插 buffer | 把長線切成幾段，每一段都夠短 |

第一種 router 會自己做。修不掉的通常是真的太長，用 buffer 切斷還可以順便改善 timing :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/antenna_fix_dark.svg">
  <img src="figs/antenna_fix.svg" alt="Cutting a long wire with buffers fixes the antenna error">
</picture>

### Hold 和 setup 都很緊的終點
有些終點 hold 不過，但是 setup 也沒有剩，在終點加 buffer 會換成 setup 不過。這種通常是一條很短的路徑和 critical path 在**最後一級才會合**，buffer 要加在短路徑進來的那支腳 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/hold_buffer_dark.svg">
  <img src="figs/hold_buffer.svg" alt="Where to add a hold buffer">
</picture>

> [!NOTE]
> **Timing 已經是 0 條了，還要繼續修嗎？**
>
> 要。後面的 filler 和 dummy metal 都會讓電容變大，現在剛好過，到時候就會不過，所以要先留一些餘裕。要留多少，看補 dummy 之後會變差多少，第一次可以先抓 10 ps，補完再看。

## VII. 檢查與存檔
```tcl
check_legality
check_routes
check_pg_connectivity -nets <所有的電源>
check_pg_drc
check_lvs -max_errors 0
report_qor -summary
```

| 檢查 | 正常的結果 |
| :--- | :--- |
| `report_qor` | Setup, hold 都是 0 條 |
| `check_routes` | DRC 0, antenna 0 |
| `check_lvs` | Short, open, floating 都是 0 |
| `check_pg_connectivity` | 浮接 0 |
| `check_pg_drc` | 跟繞線之前一樣 |

> [!WARNING]
> 如果之前放了暫時的 routing blockage，檢查前要先拿掉，不然會被當成錯誤。

## 附錄 : TPU 專案紀錄
### ECO 用的 proc (`tcl/eco.tcl`)
```tcl
source ./script/tcl/eco.tcl

set eco {}             ;# 記錄這一輪改了哪些 cell
swap_slowest 0.01      ;# 修改
fix_hold 0.002
legalize_and_route     ;# 擺合法、重接電源、只重繞動到的線
```

| Proc | 做什麼 |
| :--- | :--- |
| `swap_slowest <slack>` | 把 slack 不夠的路徑上最慢的 SVT 換成 LVT |
| `resize <cell> <ref>` | 換成指定的大小 |
| `add_repeaters <pin> {x y ...}` | 在長線中間加 buffer |
| `fix_hold <slack>` | 在終點前加 buffer，setup 不夠的會跳過 |
| `fix_slow_nets` | 在推不動的 cell 旁邊加 buffer，會跳過 clock 和 tie cell |

我們的經驗是線超過約 250 µm 就可能有 antenna 錯誤。400 ~ 700 µm 的線只補一顆不夠，每段要切到約 150 µm 以內。

### Power Pad 的 Bump
Power pad 前面的 20 顆 bump 不能用 `route_rdl_flip_chip`，因為它只接受一條 net 對一個 pad 腳，而 `VDDPST` 有 36 個腳。所以用 `bump_power_pad.tcl` 自己接 :

| 接到 | 數量 | 怎麼接 |
| :--- | :---: | :--- |
| `VDD` | 10 | 直接打 via 到正下方的 M11 strap |
| `VSS` | 4 | 同上 |
| `VDDPST` | 4 | 從 pad 畫 AP 線到前面的 bump |
| 不接 | 2 | 下面沒有 M11 |

- `VDDPST` 的 AP 線是**寫死座標**的，bump 或 pad 移動過就要重算。
- AP 線要完整蓋住 pad 上的 M11，沒有蓋滿的話 via 會打不上去。

### M6 Forbidden Pitch
`ropt5` 剩下的 DRC 幾乎都是這一種。M6 上有電源的 via，位置不在 track 上，旁邊那條 track 的線一定會犯規，重跑幾次都一樣。在錯誤的位置放 blockage 之後，89 個剩 7 個 :
```tcl
proc block_m6_pitch {} {
    set e [open_drc_error_data zroute.err]
    foreach_in_collection x [filter_collection [get_drc_errors -error_data $e *] type_name=~Forb*] {
        create_routing_blockage -layers M6 -zero_spacing -name_prefix fpb -boundary [get_attribute $x bbox]
    }
}
block_m6_pitch
route_detail -incremental true
```
如果線只是沿著同一條 track 滑到旁邊又犯規，就把**整段 track** 擋住。最後在 `05_route_final.tcl` 用 `remove_routing_blockages [get_routing_blockages fpb*]` 拿掉。

### 其他
- `ropt6` ~ `ropt8` 跑的時候 uncertainty 用 setup 0.102、hold 0.011，跑完改回 0.10 / 0.01。
- `check_pg_drc` 的基準值是 66,560，見 [02_design_planning.md](02_design_planning.md) 的附錄。
- 同一個 ICC2 如果先開過別的 library，算出來的 timing 可能會差很多。我們遇過同一個 block 一邊是 8,109 條違反、另一邊只有 37 條。數字很奇怪的時候，**開一個新的 ICC2 再量一次**。

腳本在 `src/04_APR/script/05_route.tcl` 和 `05_route_final.tcl`，手動 ECO 的完整紀錄在 `tcl/route_eco_v2.tcl`。
