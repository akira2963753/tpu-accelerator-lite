# DFM
DFM (Design for Manufacturing) 是讓晶片可以順利製造的步驟。Timing 和繞線都好了之後，這裡把 cell 之間的空隙補滿、放上 bump 的名稱，再先用 ICV 檢查一次 router 看不到的錯誤。

## I. Filler Cell
```tcl
source ./script/tcl/create_fillers.tcl
connect_pg_net
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
remove_stdcell_fillers_with_violation
```
Standard cell 只佔 core 約 10%，其他都是空的。Filler 沒有邏輯功能，用途是讓每一排的 well 和電源 rail 連續。

### 由大排到小
```tcl
proc filler_list {vt} {
    set cells {}
    foreach size {64 32 16 8 4 3 2 1} {lappend cells N16ADFP_StdCell/FILL${size}BWP16P90$vt}
    return $cells
}
```
工具會照清單的順序放，所以大的要排前面。**不能用萬用字元** `FILL*`，它會照字母順序變成 16, 1, 2, 3 ...，結果放出 307 萬顆 `FILL1`，照順序排只要約 104 萬顆。

### VT 要跟旁邊一樣
```tcl
set_vt_filler_rule -vt_type {default default} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {default vtTypelvt} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {vtTypelvt default} -filler_cells [filler_list ""]
set_vt_filler_rule -vt_type {vtTypelvt vtTypelvt} -filler_cells [filler_list LVT]
create_vtcell_fillers
create_stdcell_fillers -lib_cells [filler_list LVT]
```
製程規定同一種 VT 的區域要有最小寬度，所以 filler 的 VT 要看左右兩邊的 cell 決定，兩邊都是 LVT 才放 LVT，其他放一般的。

> [!WARNING]
> **補到一半會自己停下來**
>
> `create_stdcell_fillers` 遇到一個怎麼放都違反 VT 寬度的洞，就會**整個停掉**，後面的洞都不會補。跑完要在 log 找 `skipping the location`，有的話把洞旁邊的 SVT cell 換成 LVT，再補一次。

## II. Bump 的名稱
```tcl
source ./script/tcl/add_io_text_adfp.tcl

foreach_in_collection label [get_shapes -quiet -filter shape_type==text] {
    if {[get_attribute $label text] eq ""} {remove_shapes $label}
}
connect_pg_net -net VDDPST [get_pins */VDDPST]
```
在每顆 bump 上放 net 的名稱，LVS 才知道哪一顆是哪個訊號。沒有接線的 6 顆會得到空的名稱，要刪掉。`add_io_text_adfp.tcl` 只在 server 上。

## III. 檢查
```tcl
check_routes
check_legality
check_pg_drc
check_pg_connectivity
check_pg_missing_vias
check_lvs -max_errors 0
report_qor -summary

save_block
save_block -as CHIP:dfm.design
save_lib
```

| 檢查 | 正常的結果 |
| :--- | :--- |
| Setup, hold | 0 條 |
| Routing DRC, antenna | 0 |
| Short, open, 浮接 | 0 |
| `check_pg_drc` | 66,560 (基準值) |
| `check_pg_missing_vias` | VDD 24 (02 就有的) |

如果放完 filler 多出幾條不到 1 ps 的 setup 違反，是因為 filler 讓電容變了一點點，代表 05 的餘量留太少。

### 功耗與 IR Drop
Clock tree 和線都是真的了，這時候的功耗才準，總共 303 mW。IR drop 要**先重設供電點再跑**，原因在 [04_cts.md](04_cts.md) 的 VII。結果是 VDD 5.5 mV、VSS 7.4 mV，不到 0.8 V 的 1%。

## IV. 用 ICV 先檢查 Via
ICC2 的 router 用的是簡化過的規則，有些錯誤要用 ICV (IC Validator) 的完整規則才看得到，主要是 via 旁邊的金屬包得不夠。這些要改繞線，所以**在補 dummy 之前先修好**。

```tcl
source ./script/tcl/signoff_fix.tcl

check_signoff icv/chk1               ;# 檢查
fix_signoff icv/chk1 icv/fix1 2      ;# 讓工具自動修，最多 2 輪
check_signoff icv/chk2
show_signoff                         ;# 列出還剩哪些、在哪裡
```
`signoff_fix_drc` 修不掉的，再用 `move_via6 {x y ...} <half_width>` : 在錯誤的位置暫時禁止放 VIA6，讓 router 把 via 移開，再把禁止區拿掉。

| 步驟 | 剩下的錯誤 |
| :--- | :---: |
| `check_signoff` | 86 (`M7.EN.31`) |
| `fix_signoff` | 8 |
| `move_via6` | **0** |

> [!WARNING]
> ICV 讀的是**硬碟上的 block**，不是現在畫面上的。修完沒有 `save_block` 就再檢查一次，會看到一模一樣的錯誤。`check_signoff` 裡面已經會先存檔，自己打指令時要記得。

06 的腳本在 `src/04_APR/script/06_dfm.tcl`，via 的部分在 `tcl/signoff_fix.tcl`。
