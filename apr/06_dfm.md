# DFM
DFM (Design for Manufacturing) 是讓晶片可以順利製造的步驟。Timing 和繞線都好了之後，這裡把 cell 之間的空隙補滿、放上 bump 的名稱，再先檢查一次 router 看不到的錯誤。

## I. Filler Cell
Standard cell 不會把 core 塞滿，中間有很多空隙。空隙不能就這樣留著 :
- 每一排的 **well 要連續**，斷掉會違反製程規則。
- 每一排的**電源 rail 要連續**，不然中間的 cell 會少一條供電的路。

**Filler** 就是用來補空隙的 cell，有 well、rail 和沒有作用的 OD / poly，但是沒有邏輯功能。

```tcl
create_stdcell_fillers -lib_cells <由大到小的 filler>
connect_pg_net
remove_stdcell_fillers_with_violation
```

### 由大排到小
工具會照清單的順序放，所以大的要排前面，先用大的填，剩下的小縫再用小的補。

> [!WARNING]
> **不要用萬用字元** `FILL*`。它會照字母順序變成 16, 1, 2, 3 ...，結果放出一大堆最小的 filler，檔案變很大。

### VT 要跟旁邊一樣
不同的 VT 是用不同的光罩做出來的，而製程規定同一種 VT 的區域有**最小寬度**。如果兩顆 LVT 中間夾了一顆很窄的 SVT filler，那一小塊就會太窄。所以 filler 的 VT 要看左右兩邊的 cell 決定 :
```tcl
set_cell_vt_type -lib_cells <pattern> -vt_type <type>
set_vt_filler_rule -vt_type {<左邊的 VT> <右邊的 VT>} -filler_cells <filler>
create_vtcell_fillers
```

> [!WARNING]
> **補到一半會自己停下來**
>
> `create_stdcell_fillers` 遇到一個怎麼放都違反 VT 寬度的洞，就會**整個停掉**，後面的洞都不會補。跑完要在 log 找 `skipping the location`，有的話把洞旁邊的 cell 換成另一種 VT，再補一次。

> **以 TPU 為例**
>
> Standard cell 只佔 core 約 10%，所以 filler 特別多，由大排到小要約 104 萬顆，用萬用字元則是 307 萬顆 `FILL1`。兩邊都是 LVT 才放 LVT 的 filler，其他都放 SVT :
> ```tcl
> set_vt_filler_rule -vt_type {default default} -filler_cells [filler_list ""]
> set_vt_filler_rule -vt_type {default vtTypelvt} -filler_cells [filler_list ""]
> set_vt_filler_rule -vt_type {vtTypelvt default} -filler_cells [filler_list ""]
> set_vt_filler_rule -vt_type {vtTypelvt vtTypelvt} -filler_cells [filler_list LVT]
> create_vtcell_fillers
> create_stdcell_fillers -lib_cells [filler_list LVT]
> ```

## II. Bump 的名稱
GDS 裡只有圖形，沒有名字。要在每顆 bump 上放一個文字，寫上 net 的名稱，之後 LVS 才知道哪一顆是哪個訊號。文字要放在規則檔指定的 layer 上，不然 LVS 讀不到。

## III. 檢查
```tcl
check_routes
check_legality
check_pg_drc
check_pg_connectivity
check_pg_missing_vias
check_lvs -max_errors 0
report_qor -summary
report_power
```
Filler 有金屬，會讓旁邊的線電容變大一點點。如果補完多出幾條很小的 setup 違反，代表 05 的餘裕留太少。

這時候 clock tree 和線都是真的了，**功耗和 IR drop 會比前面準**，要再看一次 :
```tcl
analyze_power_plan -nets {VDD VSS} -analyze_power -voltage <voltage>
```
想要更準，還要讀入模擬產生的 switching activity (SAIF)。不然工具不知道每個訊號多久切換一次，只能用預設值猜。

> **以 TPU 為例**
>
> | 項目 | 結果 |
> | :--- | :--- |
> | Setup, hold | 0 條 |
> | Routing DRC, antenna, short, open | 0 |
> | 功耗 | 303 mW |
> | IR drop | VDD 5.5 mV、VSS 7.4 mV，不到 0.8 V 的 1% |
>
> 功耗和 IR drop 都**沒有讀入 SAIF**，而且是在慢的 scenario (`Mfunc:max`) 算的，實際工作時可能更大。

## IV. 先用 Signoff 的規則檢查一次
Router 用的是簡化過的規則，跑得比較快，但是有些錯誤看不到，最常見的是 **via 旁邊的金屬包得不夠** (enclosure)。這些要改繞線才修得好，所以在輸出 GDS、補 dummy **之前**就要先找出來。

ICC2 可以直接呼叫 **ICV** (IC Validator)，用跟 sign-off 一樣的規則檔來檢查 :
```tcl
set_app_options -name signoff.check_drc.runset -value <DRC 規則檔>
set_app_options -name signoff.physical.layer_map_file -value <GDS layer map>
set_app_options -name signoff.physical.merge_stream_files -value [list <各個 IP 的 GDS>]

save_block
signoff_check_drc -select_rules { <要檢查的規則> }
signoff_fix_drc -max_number_repair_loop <n> -select_rules { <要修的規則> }
```
- `-select_rules` : 只挑繞線造成的規則。密度類的還沒補 dummy，現在一定不會過，不用看。
- `signoff_fix_drc` : 讓工具自己改繞線。修不掉的再手動處理，例如在錯誤的位置暫時禁止放 via，讓 router 把它移開。
- 修完要**重新看一次 timing**，因為線動過了。

> [!WARNING]
> ICV 讀的是**硬碟上的 block**，不是現在畫面上的。修完沒有 `save_block` 就再檢查一次，會看到一模一樣的錯誤。

> **以 TPU 為例**
>
> | 步驟 | 剩下的錯誤 |
> | :--- | :---: |
> | 第一次檢查 | 86 (`M7.EN.31`) |
> | `signoff_fix_drc` | 8 |
> | 手動移動 via | **0** |

## 附錄 : TPU 專案紀錄
### Filler
`create_fillers.tcl` 用 `filler_list` 這個 proc 產生由大到小的清單 :
```tcl
proc filler_list {vt} {
    set cells {}
    foreach size {64 32 16 8 4 3 2 1} {lappend cells N16ADFP_StdCell/FILL${size}BWP16P90$vt}
    return $cells
}
```
補完一樣要 `connect_pg_net`，再把 `VDDPST` 的電壓設回來。

### Bump 的名稱
```tcl
source ./script/tcl/add_io_text_adfp.tcl

foreach_in_collection label [get_shapes -quiet -filter shape_type==text] {
    if {[get_attribute $label text] eq ""} {remove_shapes $label}
}
connect_pg_net -net VDDPST [get_pins */VDDPST]
```
沒有接線的 6 顆 bump 會得到空的名稱，要刪掉。`add_io_text_adfp.tcl` 只在 server 上。

### ICV 檢查的 proc (`tcl/signoff_fix.tcl`)
```tcl
source ./script/tcl/signoff_fix.tcl

check_signoff icv/chk1               ;# 檢查，裡面會先存檔
fix_signoff icv/chk1 icv/fix1 2      ;# 讓工具自動修，最多 2 輪
check_signoff icv/chk2
show_signoff                         ;# 列出還剩哪些、在哪裡
```
`move_via6 {x y ...} <half_width>` 會在錯誤的位置暫時禁止放 VIA6，重繞之後再把禁止區拿掉。

### 檢查的基準值
- `check_pg_drc` : 66,560
- `check_pg_missing_vias` : VDD 24
- IR drop 要**先重設供電點再跑**，原因在 [04_cts.md](04_cts.md) 的附錄。

存成 `dfm`。腳本在 `src/04_APR/script/06_dfm.tcl`，via 的部分在 `tcl/signoff_fix.tcl`。
