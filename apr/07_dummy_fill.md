# Dummy Fill
製造時每一層金屬都要磨平 (CMP)，某個區域金屬太少就會磨得比別人深，所以規則規定每一層都要有**最低密度**。我們的線不夠密，要在空白的地方補上沒有功能的 dummy。

沒有補的話，signoff DRC 會有約 17 萬個錯誤，幾乎都是密度問題。

Dummy 雖然沒有接任何訊號，但是會增加旁邊線的電容，讓 timing 變差。所以補完一定要**讀回 ICC2 重新算 timing**，不過就修，修完再重補一次 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/fill_loop_dark.svg">
  <img src="figs/fill_loop.svg" alt="Dummy fill loop">
</picture>

檔案的編號代表第幾次補，像 `CHIP_F1.gds` 對應 `icv/f1`, `icv/b1`。我們最後補到第 3 次。

## I. 輸出 GDS
```tcl
set GDS CHIP.gds
source ./script/07_streamout.tcl
```
GDS 是最後交給工廠的版圖檔。ICC2 裡的 cell 只有外框和 pin，所以輸出時要把真正的內容從各個 IP 的 GDS 合併進來 :
```tcl
write_gds -merge_files [list \
    $COLLATERALS/IP/stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds \
    $COLLATERALS/IP/stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds \
    $COLLATERALS/IP/bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds \
    $COLLATERALS/IP/sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds \
] -layer_map stream_out_map -units 1000 -long_names $GDS
```
- **`-layer_map`** : ICC2 的 layer 名稱對應到 GDS 的編號。
- 腳本第一次跑的時候會多做兩件事 : 在 layer `108;250` 畫出晶片的邊界，再把 PDK 的 map 複製一份成 `stream_out_map`，加上這一層。

> [!NOTE]
> 加的那一行格式是 `CUSTOM_CB:CUSTOM 108 250`，layer 和 purpose 中間是**冒號**。寫成空格會報 `GDS-040`。

## II. 補 Dummy
```bash
tcsh                                      # icv 的路徑只設在 tcsh
sh script/10_fill_drc.sh fill CHIP.gds 1
```
這一步在 terminal 用 ICV 跑，不是在 ICC2 裡面 :

| 規則檔 | 補什麼 | 輸出 |
| :--- | :--- | :--- |
| FEOL | OD, poly | `icv/f1/FEOL.gds` |
| BEOL | 每一層金屬 | `icv/b1/BEOL.gds` |

兩個跑完之後，腳本會接著做 :
1. **`fix_feol.py`** : 晶片左上角的 dummy 離 IO corner 差一點點，poly 的間距不過，把那 3 個陣列稍微拉開。
2. **`merge_fill.py`** : 把 FEOL、BEOL 的 dummy 合併進 `CHIP.gds`，得到 `CHIP_F1.gds`。

> [!WARNING]
> - `fix_feol.py` 的座標**只適用這個 floorplan**。換了 floorplan 要先不跑它，看 DRC 錯在哪裡再重新填，直接沿用舊座標會多出約 2,500 個錯誤。
> - 不要用 ICC2 的 `signoff_create_metal_fill`，它顯示成功，但是 dummy 沒有寫進設計。
> - 不要用 Calibre 的 `layout filemerge -createtop` 合併，它會把沒用到的 cell 全部放到 (0, 0)，多出 200 多萬個假的錯誤。

## III. 讀回 ICC2 看 Timing
```tcl
set FILL icv/b1/BEOL.gds
source ./script/tcl/read_fill.tcl
```
```tcl
# read_fill.tcl 的主要指令
read_fill_from_stream -gds $FILL -layer_map fill_in_map -merge_action replace_all
set_extraction_options -real_metalfill_extraction floating
update_timing -full
report_qor -summary
```
只要讀 BEOL，因為影響線的電容的是金屬。`floating` 表示這些金屬沒有接任何電位。腳本會自己產生 `fill_in_map`，告訴工具每一種 dummy 是哪一層。

看到 `unsupported usage_type use_all` 的 warning 可以忽略。

## IV. Timing 不過就 ECO
做法和 [05_route.md](05_route.md) 的 V 一樣，用 `eco.tcl` 裡的 proc 修，修完重補 filler 和 dummy。這次的過程 :

| 版本 | Setup (WNS / 條數) | Hold (WNS / 條數) |
| :--- | :---: | :---: |
| 補 dummy 之前 | 0 | 0 |
| 第 1 次補完 | -30 ps / 152 | -1.9 ps / 8 |
| 修完，第 2 次補完 | -3.8 ps / 2 | 0 |
| 再修，**第 3 次補完** | **0** (+2.8 ps) | **0** (+0.6 ps) |

每一輪的步驟 :
```tcl
remove_fill_cells [get_fill_cells]                      ;# 拿掉讀進來的 dummy
remove_cells [get_cells -filter ref_name=~FILL*BWP16P90*]    ;# 拿掉 filler

set eco {}
swap_slowest 0.003
fix_hold 0.002
fix_slow_nets
legalize_and_route
```
修好之後重跑 `create_fillers.tcl` 和 [06_dfm.md](06_dfm.md) 的檢查，再輸出新的 GDS、補新的 dummy。

- **修的時候要留餘量**，因為重補 dummy 之後數字還會再變。
- **線有動過就要重補**，舊的 dummy 會跟新的線撞在一起。

> [!NOTE]
> **最後只差幾 ps 的時候**
>
> 把關鍵路徑上的 cell 從 20 nm 通道換成 16 nm (`BWP20P90` 換成 `BWP16P90`)，VT 不變。腳位和 VT 層都一樣，所以**繞線、filler、dummy 都不用重做**。第 3 次就是這樣換了 4 顆，從 -3.8 ps 變成 0 條 :
> ```tcl
> size_cell $U/$c $LIB_STD/[string map {20P90 16P90} $ref]
> ```

Timing 過了之後，先把讀進來的 dummy 拿掉再輸出最後的 GDS，用它補一次 dummy，最後再讀回來確認一次。這次就是 `CHIP3.gds` 補成 `CHIP_F3.gds`，讀回來存成 `fill3`。

腳本在 `src/04_APR/script/07_streamout.tcl`, `10_fill_drc.sh`，ECO 的完整紀錄在 `tcl/fill_eco_v2.tcl`。
