# Dummy Fill
Layout 的功能已經完整了，但是還不能製造，因為金屬的分布不平均。這一步把 GDS 輸出，在空白的地方補上沒有功能的 **dummy**，再確認 timing 沒有因此變差。

## I. 為什麼要補 Dummy
每做完一層金屬，都要把表面磨平，才能再做下一層，這叫 **CMP** (Chemical Mechanical Polishing)。磨掉的深度跟**附近的金屬密度**有關 : 線很密的地方磨得比較快，空的地方磨得比較慢。密度差太多，表面就會高低不平，影響上面的每一層，線的電阻也會改變。在空的地方補 dummy，是為了讓每個地方的密度差不多 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/cmp_fill_dark.svg">
  <img src="figs/cmp_fill.svg" alt="Cross section after polishing">
</picture>

所以規則會規定每一層、每一塊區域都要有**最低密度** (參考 [CMP Fill Synthesis: A Survey of Recent Studies](https://vlsicad.ucsd.edu/Publications/Journals/j84.pdf))。OD 和 poly 也有一樣的要求，因此 dummy 分成兩種 :

| 種類 | 補什麼 |
| :--- | :--- |
| FEOL (Front End of Line) | OD, poly，電晶體那幾層 |
| BEOL (Back End of Line) | 每一層金屬 |

### Dummy 會影響 Timing
Dummy 雖然沒有接任何訊號，但是它是金屬，靠近訊號線就會**增加電容**，讓線變慢。越長的線受影響越大。所以補完一定要**讀回 ICC2 重新算 timing**，不過就修，修完再重補一次 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/fill_loop_dark.svg">
  <img src="figs/fill_loop.svg" alt="Dummy fill loop">
</picture>

> **以 TPU 為例**
>
> 沒有補的話，signoff DRC 會有約 17 萬個錯誤，幾乎都是密度問題。補完之後 setup 從 0 條變成 -30 ps、152 條違反，一共補了 3 次才收完。

## II. 輸出 GDS
```tcl
write_gds -merge_files [list <StdCell.gds> <IO.gds> <SRAM.gds> ...] \
    -layer_map <layer map> -units <n> -long_names <output.gds>
```
GDS 是最後交給工廠的版圖檔，裡面只有圖形，每個圖形用一組數字代表它是哪一層。

- **`-merge_files`** : ICC2 裡的 cell 只有外框和 pin，所以要把真正的內容從各個 IP 的 GDS 合併進來。漏掉的話，那些 cell 在版圖裡就是空的。
- **`-layer_map`** : ICC2 的 layer 名稱對應到 GDS 的編號，工廠會提供。格式是 `layer:purpose  編號  datatype`，layer 和 purpose 中間是**冒號**。
- 有些規則檔還需要一層代表**晶片的邊界**，要自己畫上去再輸出。

## III. 補 Dummy
Dummy 要放哪裡、多大、離訊號線多遠，工廠會提供現成的規則檔。用 ICV 執行，讀入 GDS，輸出一份只有 dummy 的 GDS :
```bash
icv -i <chip.gds> -f GDSII -c <top cell> <FEOL 規則檔>
icv -i <chip.gds> -f GDSII -c <top cell> <BEOL 規則檔>
```
FEOL 和 BEOL 互相獨立，可以同時跑。跑完把兩份 dummy 跟原本的 GDS **合併成一個檔案**，拿去做 sign-off。

## IV. 讀回 ICC2 看 Timing
```tcl
read_fill_from_stream -gds <BEOL dummy.gds> -layer_map <fill map> -merge_action replace_all
set_extraction_options -real_metalfill_extraction floating
update_timing -full
report_qor -summary
```
- 只要讀 BEOL，因為影響線的電容的是金屬。
- **`-layer_map`** : 告訴工具 dummy 的每個編號是哪一層。Dummy 的 datatype 跟一般的線不同，要另外寫一份。
- **`replace_all`** : 重補之後再讀，會把舊的換掉。
- **`floating`** : 表示這些金屬沒有接任何電位。這個要跟實際的 dummy 一致，算出來的電容才對。

## V. Timing 不過就 ECO
方法跟 [05_route.md](05_route.md) 的 VI 一樣，但是現在 filler 和 dummy 都在，要先拿掉才有空間改 :
```tcl
remove_fill_cells [get_fill_cells]       ;# 拿掉讀進來的 dummy
remove_cells <filler cells>              ;# 拿掉 filler

# 修改 → 擺合法 → route_eco

# 重補 filler → 重跑 06 的檢查 → 輸出 GDS → 補 dummy → 讀回來
```
兩個原則 :
- **要留餘裕**。重補之後 dummy 的位置會不一樣，數字還會再變，剛好修到 0 通常不夠。
- **線有動過就要重補**。舊的 dummy 會跟新的線撞在一起，BEOL 一定要重跑。有加 cell 或移動 cell 的話，FEOL 也要重跑。補完 DRC 要再檢查一次。

> [!NOTE]
> **最後只差幾 ps 的時候**
>
> 找**外框、pin、VT 都一樣，只有通道長度不同**的版本來換。通道短的比較快，而且繞線、filler、dummy 都不用重做。

> **以 TPU 為例**
>
> | 版本 | Setup (WNS / 條數) | Hold (WNS / 條數) |
> | :--- | :---: | :---: |
> | 補 dummy 之前 | 0 | 0 |
> | 第 1 次補完 | -30 ps / 152 | -1.9 ps / 8 |
> | 修完，第 2 次補完 | -3.8 ps / 2 | 0 |
> | 再修，**第 3 次補完** | **0** (+2.8 ps) | **0** (+0.6 ps) |
>
> 最後那 3.8 ps 是把關鍵路徑上的 4 顆 cell 從 20 nm 通道換成 16 nm (`BWP20P90` → `BWP16P90`) 修好的。

## 附錄 : TPU 專案紀錄
### 完整的指令
檔案的編號代表第幾次補，像 `CHIP_F1.gds` 對應 `icv/f1`, `icv/b1` :
```tcl
# ICC2 : 輸出 GDS
set GDS CHIP.gds
source ./script/07_streamout.tcl
```
```bash
# Terminal : 補 dummy，icv 的路徑只設在 tcsh
tcsh
sh script/10_fill_drc.sh fill CHIP.gds 1
```
```tcl
# ICC2 : 讀回來
set FILL icv/b1/BEOL.gds
source ./script/tcl/read_fill.tcl
```
- `07_streamout.tcl` 第一次跑的時候，會在 layer `108;250` 畫出晶片的邊界，再把 PDK 的 map 複製一份成 `stream_out_map`，加上 `CUSTOM_CB:CUSTOM 108 250`。寫成空格會報 `GDS-040`。
- `10_fill_drc.sh` 補完之後會跑 `fix_feol.py` 和 `merge_fill.py`。前者把晶片左上角離 IO corner 太近的 3 個 dummy 陣列拉開，後者合併成 `CHIP_F1.gds`。
- `read_fill.tcl` 會自己產生 `fill_in_map`。看到 `unsupported usage_type use_all` 的 warning 可以忽略。

> [!WARNING]
> `fix_feol.py` 的座標**只適用這個 floorplan**。換了 floorplan 要先不跑它，看 DRC 錯在哪裡再重新填，直接沿用舊座標會多出約 2,500 個錯誤。

### ECO 每一輪的指令
```tcl
remove_fill_cells [get_fill_cells]
remove_cells [get_cells -filter ref_name=~FILL*BWP16P90*]

set eco {}
swap_slowest 0.003
fix_hold 0.002
fix_slow_nets
legalize_and_route
```
換通道長度的寫法 :
```tcl
size_cell $U/$c $LIB_STD/[string map {20P90 16P90} $ref]
```
Timing 過了之後，先把讀進來的 dummy 拿掉再輸出最後的 GDS (`CHIP3.gds`)，補一次 dummy 變成 `CHIP_F3.gds`，再讀回來確認一次，存成 `fill3`。

### 試過不能用的做法

| 做法 | 結果 |
| :--- | :--- |
| ICC2 的 `signoff_create_metal_fill` | 顯示成功，但是 dummy 沒有寫進設計 |
| Calibre 的 `layout filemerge -createtop` | 把沒用到的 cell 全部放到 (0, 0)，多出 200 多萬個假的錯誤 |

腳本在 `src/04_APR/script/07_streamout.tcl`, `10_fill_drc.sh`，ECO 的完整紀錄在 `tcl/fill_eco_v2.tcl`。
