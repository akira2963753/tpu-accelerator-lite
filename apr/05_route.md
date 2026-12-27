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

## I. 跑之前的設定
### 先鎖住 bump 的 net
```tcl
set bump_all [get_nets -of_objects [get_pins -physical_context default_bump_array_*/BUMP]]
set bump_all [remove_from_collection $bump_all [get_nets {VDD VSS}]]
set bump_net [filter_collection $bump_all name!~_default_rdl_*]
puts "signal bump nets: [sizeof_collection $bump_net]"          ;# 26

remove_routes -nets $bump_all -global_route -detail_route
set_attribute $bump_all physical_status locked
```
Pad 到 bump 的線要走最上面的 AP 層，而且寬度不一樣，不能給一般的 router 繞。先把它們鎖住，等 III 再用專門的指令畫。

### 限制繞線層
```tcl
set_ignored_layers -max_routing_layer M10
check_routability
```
M11 已經在 04 拿去當電源 strap，訊號最高只能走到 M10。`check_routability` 會先檢查有沒有 cell 重疊、pin 被擋住這類一定繞不過的問題。

### App Options 與 Antenna Rule
```tcl
source ./script/tcl/route_app_options.tcl
set_app_options -name route.common.concurrent_redundant_via_mode -value reserve_space
set_app_options -name route.common.post_detail_route_redundant_via_insertion -value off
source /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M_Antenna.10a.tcl
```
- `route_app_options.tcl` 讓 global, track, detail 三個階段都看 timing，並且打開 crosstalk 分析。
- **Antenna rule 要自己讀進來**，不讀的話工具不會檢查，到 signoff 才會發現。

> [!NOTE]
> 開始之前先用 `report_clocks -skew` 確認 setup uncertainty 是 **0.10**，不是 03 的 0.14。

## II. route_auto
```tcl
route_auto
save_block -as CHIP:rt_auto.design

report_qor -summary
check_routes
```
`route_auto` 會依序跑三個階段 :

| 階段 | 做什麼 |
| :--- | :--- |
| Global route | 把晶片切成小格子 (GRC)，決定每條線經過哪些格子 |
| Track assignment | 決定每條線走哪一條 track |
| Detail route | 畫出真正的線和 via，再修 DRC |

繞完 setup 會從 04 的 60 條變成 3,322 條，**這是正常的**。主要原因是 crosstalk : 兩條線靠太近，旁邊的線在切換時會拖慢自己。這在 03, 04 都還看不到，所以 03 才要先多留 0.04 ns。

## III. 訊號 Bump (RDL)
```tcl
create_routing_rule RDL -widths {AP 6}
set_routing_rule -rule RDL $bump_net
set_attribute $bump_net physical_status unrestricted
route_rdl_flip_chip -layers AP -nets $bump_net
set_attribute $bump_net physical_status locked
```
RDL (Redistribution Layer) 就是 AP 層上從 pad 拉到 bump 的線，這裡用 6 µm 寬。先解鎖 26 條訊號 net，畫完再鎖回去。

### Power Pad 的 Bump
```tcl
source ./script/tcl/bump_power_pad.tcl
check_pg_drc
check_pg_connectivity -nets VDDPST
```
Power pad 前面的 20 顆 bump 不能用 `route_rdl_flip_chip`，因為它只接受一條 net 對一個 pad 腳，而 `VDDPST` 有 36 個腳。所以改成自己接 :

| 接到 | 數量 | 怎麼接 |
| :--- | :---: | :--- |
| `VDD` | 10 | 直接打 via 到正下方的 M11 strap |
| `VSS` | 4 | 同上 |
| `VDDPST` | 4 | 從 pad 畫 AP 線到前面的 bump |
| 不接 | 2 | 下面沒有 M11 |

> [!WARNING]
> - `VDDPST` 的 AP 線是**寫死座標**的，bump 或 pad 移動過就要重算。
> - AP 線要完整蓋住 pad 上的 M11，沒有蓋滿的話 via 會打不上去。
> - 漏掉這一步的話，**整顆晶片的 IO 都沒有 1.8 V**，要用 `check_pg_connectivity -nets VDDPST` 確認。

## IV. route_opt
```tcl
set_app_options -name time.si_enable_analysis -value true
set_app_options -name route_opt.flow.enable_ccd -value true
route_opt

foreach i {2 3 4 5} {
    route_detail -incremental true -initial_drc_from_input true
    route_opt
    ...
}
```
`route_opt` 用真實的線修 timing，會換 cell 大小、加 buffer、移動 clock。它修 timing，前面的 `route_detail -incremental` 修 DRC 和 antenna，兩個會互相影響，所以要輪流跑好幾輪 :

| Block | Setup (WNS / 條數) | Hold (WNS / 條數) | DRC | Antenna |
| :--- | :---: | :---: | :---: | :---: |
| `rt_auto` | -0.33 / 3,322 | -0.09 / 1,905 | 323 | 52 |
| `ropt2` | -0.03 / 146 | -0.01 / 36 | - | 4 |
| `ropt3` | -0.01 / 32 | -0.01 / 16 | 90 | 4 |
| `ropt5` | -0.00 / 24 | -0.01 / 16 | 89 | 0 |
| `ropt6` | -0.01 / 9 | -0.00 / 2 | 3 | 0 |
| `ropt8` | -1.6 ps / 2 | 0 | 1 | 0 |
| **`route`** (手動 ECO 後) | **0** | **0** | **0** | **0** |

前兩三輪進步最多，到 `ropt5` 就停住了，後面要換方法。

### M6 Forbidden Pitch
`ropt5` 剩下的 DRC 幾乎都是這一種。M6 上有電源的 via，位置不在 track 上，旁邊那條 track 的線一定會犯規，重跑幾次都一樣。解法是在錯誤的位置放 blockage，逼線換到別條 track，89 個就剩 7 個 :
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
如果線只是沿著同一條 track 滑到旁邊又犯規，就把**整段 track** 擋住。

### 收尾的兩個技巧
- **把 IO 交給 CCD** : 輸出 pad 自己就要 0.57 ns，路徑上沒有東西可以縮，只能再調 clock。用 `ccd.targeted_ccd_path_groups` 指定 `IN`, `OUT`。
- **暫時加嚴 uncertainty** : `route_opt` 會留下幾條不到 1 ps 的違反。跑的時候用 setup 0.102、hold 0.011，**跑完一定要改回 0.10 / 0.01 再看結果**。

## V. 手動 ECO
`05_route.tcl` 跑到 `ropt8` 就會停下來，剩下的每次都不一樣，沒辦法寫成固定的腳本，要自己看報告修。常用的動作整理在 `tcl/eco.tcl` :
```tcl
source ./script/tcl/eco.tcl

set eco {}             ;# 記錄這一輪改了哪些 cell
swap_slowest 0.01      ;# 修改
fix_hold 0.002
legalize_and_route     ;# 擺合法、重接電源、只重繞動到的線
```

| Proc | 做什麼 | 用在哪裡 |
| :--- | :--- | :--- |
| `swap_slowest <slack>` | 把 slack 不夠的路徑上最慢的 SVT 換成 LVT | Setup。大小一樣，不用重擺重繞，**先試這個** |
| `resize <cell> <ref>` | 換成指定的大小 | Setup |
| `add_repeaters <pin> {x y ...}` | 在長線中間加 buffer | Setup, antenna |
| `fix_hold <slack>` | 在終點前加 buffer | Hold |
| `fix_slow_nets` | 在推不動的 cell 旁邊加 buffer | Max transition, max capacitance |

### Antenna
製造時金屬線會累積電荷，線太長又只接到 gate，電荷就會把 gate 打壞。中間插 buffer 切成幾段，每一段就都夠短 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/antenna_fix_dark.svg">
  <img src="figs/antenna_fix.svg" alt="Cutting a long wire with buffers fixes the antenna error">
</picture>

我們的經驗是超過約 250 µm 就可能出事。400 ~ 700 µm 的線只補一顆不夠，每段要切到約 150 µm 以內。

### Hold 和 setup 都很緊的終點
有些終點 hold 不過，但是 setup 也沒有剩，在終點加 buffer 會換成 setup 不過。這種通常是一條很短的路徑和 critical path 在**最後一級才會合**，buffer 要加在短路徑進來的那支腳 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/hold_buffer_dark.svg">
  <img src="figs/hold_buffer.svg" alt="Where to add a hold buffer">
</picture>

> [!NOTE]
> **為什麼 timing 已經是 0 條了，還要繼續修？**
>
> 後面的 filler 和 dummy metal 都會讓電容變大，現在剛好過，到時候就會不過。所以 slack 不到 10 ps 的路徑，要先把上面最慢的 cell 換成 LVT，留一點餘量。

## VI. 檢查與存檔
```tcl
source ./script/05_route_final.tcl
```
```tcl
# 05_route_final.tcl
remove_routing_blockages [get_routing_blockages fpb*]

check_legality
check_routes
check_pg_connectivity -nets {VDD VSS VDDPST}
check_pg_drc
check_lvs -max_errors 0
report_qor -summary
```
第一行把剛剛的 M6 blockage 拿掉，不然 `check_pg_drc` 會把每一塊都當成錯誤。

| 檢查 | 正常的結果 |
| :--- | :--- |
| `report_qor` | Setup, hold 都是 0 條 |
| `check_routes` | DRC 0, antenna 0 |
| `check_lvs` | Short, open, floating 都是 0 |
| `check_pg_connectivity` | 浮接 0 |
| `check_pg_drc` | 66,560 (基準值) |

> [!WARNING]
> 同一個 ICC2 如果先開過別的 library，算出來的 timing 可能會差很多。我們遇過同一個 block 一邊是 8,109 條違反、另一邊只有 37 條。數字很奇怪的時候，**開一個新的 ICC2 再量一次**。

05 的腳本在 `src/04_APR/script/05_route.tcl` 和 `05_route_final.tcl`，手動 ECO 的完整紀錄在 `tcl/route_eco_v2.tcl`。
