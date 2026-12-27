# Design Setup
這一步把 [00_prepare.md](00_prepare.md) 準備好的東西全部讀進 ICC2，並且存成第一個版本。還不會擺任何 cell，但是**這裡設錯，後面每一步的數字都會錯**，而且不一定會有錯誤訊息，所以重點在最後的檢查。

## I. 建立 Library
ICC2 用 library 和 block 兩層來管理設計 :
- **Library** : 一個專案一個，裡面記錄用了哪些 ndm、哪個 technology file。
- **Block** : 設計在某個階段的樣子。每次用新的名字存檔，就會多一個 block，可以當成版本控制，做錯了就從前一個重來。

```tcl
create_lib <library> -ref_libs { <各個 .ndm> } -technology <tech.tf>
```
這一步我們會使用指令來進行建立，原因是 ICC2 的 GUI 中 ndm 沒辦法選取資料夾 (ndm 是資料夾形式)，它只能夠選取檔案。

> [!WARNING]
> 已經有同名的 library 時，`create_lib` 會失敗。要重跑就先確認舊的不要了，再刪掉或換名字。

<p>
  <img src="figs/icc2_block_operations.png" alt="ICC2 block operations" width="49%">
  <img src="figs/icc2_library_commands.png" alt="ICC2 design library commands" width="49%">
</p>

以上是所有跟 library 相關的 commands，比較常用的是 `report_ref_libs`，可以用來查看我們設定的 ndm 是否都有匯入進來。如果漏了一些 ndm，也可以透過 `set_ref_libs` 來設定。

> [!WARNING]
> Library 記的是 ndm 的**絕對路徑**，就算建立時寫的是相對路徑也一樣。APR 資料夾改名或搬走之後，打開 library 會出現 `FILE-002`，要重新指定再存檔 :
> ```tcl
> open_lib <library>
> set_ref_libs -library <library> -ref_libs { <各個 .ndm> }
> report_ref_libs          ;# 每個 ndm 前面都要有 *
> save_lib <library>
> ```

### Technology File
Technology file (`.tf`) 告訴工具這個製程的規則，不用自己寫，工廠會提供 :
- 金屬堆疊層的結構 : 定義了 M1 ~ Mn 的順序、方向（水平 / 垂直）、pitch、width、spacing ...... 等
- Via 屬性 : 不同層間的 via 類型、尺寸、電阻
- Layer Rule 屬性 : 每一層的電氣、幾何與設計規則（ex, wire width、spacing、area）
- Routing Rule : 各層支援 routing 的方向、preferred direction、wire class 等
- DRC Rule : 基礎的 DRC (Design Rule Check) 設定，如 minimum area、minimum enclosure
- Antenna rule : 定義金屬層在製程中會造成 antenna effect 的條件與限制
- Electromigration (EM) Rule : 限制電流密度、用於 IR drop / reliability 檢查

<img src="figs/tech_file_m1_layer.png" alt="M1 layer definition in the technology file" width="1000">

> [!NOTE]
> 不是每個製程都會把上面全部放進 `.tf`。例如 antenna rule 常常是另外一個檔案，要在繞線之前自己讀進來。

> **以 TPU 為例**
>
> ```tcl
> create_lib CHIP -ref_libs {
>     NDM/ADFP_stdIO_physical_only.ndm
>     NDM/N16ADFP_StdCell.ndm
>     NDM/N16ADFP_StdIO.ndm
>     NDM/sram.ndm
> } \
>     -technology /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf
> ```

## II. 讀入 Netlist
```tcl
read_verilog <netlist.v> -top <top module>
link_block  ;# 這個指令會自動執行，不打也無所謂
```
`link_block` 跟 DC 的 `link` 一樣，把 netlist 裡的每個 instance 對應到 library 的 cell。如果有對不到的 cell，代表少了某個 ndm，**一定要先解決**，不然那顆 cell 會變成沒有大小、沒有 timing 的黑盒子。

## III. 讀入 UPF
Verilog 的 netlist 只有訊號，沒有寫電源怎麼接。**UPF** (Unified Power Format) 補上這個部分 : 有哪些電源、哪些 cell 用哪一組 :
```tcl
create_supply_net <net>                      ;# 有哪些電源線
create_supply_set <set> -function {power <VDD>} -function {ground <VSS>}
create_power_domain <domain> -supply {primary <set>}
create_supply_port <port> -domain <domain> -direction in
connect_supply_net <net> -ports {<port>}
```
就算整顆晶片只有一種 core 電壓，包了 IO pad 之後也會有兩組電源，core 用低電壓、IO 用高電壓。

> **以 TPU 為例**
>
> 只有一個 power domain，三條電源 :
>
> | Supply | 用途 | 電壓 (slow / fast) |
> | :---: | :---: | :---: |
> | `VDD` | Core | 0.72 / 0.88 V |
> | `VDDPST` | IO pad | 1.62 / 1.98 V |
> | `VSS` | Ground | 0 V |
>
> 用 `source ./CHIP.upf` 讀入，`commit_upf` 在這裡先不執行。

## IV. 讀入 RC 檔 (TLU+)
Table Look-Up Plus 檔案裡面包含了每一層 metal 以及 via 的詳細 RC 參數，讓 EDA tool 能夠通過查表快速計算出導線的 RC 延遲。

金屬的厚度和寬度在製造時也會有偏差，所以跟 cell 一樣分成 worst 和 best :
```tcl
read_parasitic_tech -tlup <worst 的檔案> -name <rc worst>
read_parasitic_tech -tlup <best 的檔案> -name <rc best>

report_lib -parasitic_tech [current_lib]
```
這裡只是把檔案讀進來並取名字，**哪個 corner 用哪一個**，是在 corner 檔裡用 `set_parasitic_parameters` 指定的。最基本的搭配是慢的 corner 用 worst、快的用 best，**配反了不會報錯**。

## V. 設定 Site 與繞線方向
```tcl
set_attribute [get_site_defs <site>] is_default true
set_attribute [get_site_defs <site>] symmetry Y
set_attribute [get_layers <直的那幾層>] routing_direction vertical
set_attribute [get_layers <橫的那幾層>] routing_direction horizontal
set_attribute [get_layers M1] track_offset <offset>
report_ignored_layers
```
- **Site** : standard cell 擺放的最小格子，之後 row 都由它組成。`symmetry Y` 表示 cell 可以左右翻轉。
- **Routing direction** : 相鄰兩層要互相垂直。同一層都走同方向才排得密，要轉彎就換一層。
- **`track_offset`** : track 起點的偏移量，讓 track 對齊 cell 的 pin。沒對齊的話，router 會很難接到 pin。
- `report_ignored_layers` : 確認沒有哪一層被禁止繞線。

> **以 TPU 為例**
>
> ```tcl
> set_attribute [get_site_defs unit] is_default true
> set_attribute [get_site_defs unit] symmetry Y
> set_attribute [get_layers {M1}] track_offset 0.045
> set_attribute [get_layers {M1 M3 M5 M7 M9 M11}] routing_direction vertical
> set_attribute [get_layers {M2 M4 M6 M8 M10 AP}] routing_direction horizontal
> ```
> 0.045 µm 是 M1 pitch 的一半。

## VI. 讀入 MCMM
```tcl
source -echo <mcmm.tcl>
```
裡面的順序是**先載入 corner 檔，再讀 SDC**。後讀的會蓋掉先讀的，這就是為什麼 SDC 裡的 `set_operating_conditions` 一定要先拿掉。

最後用 `set_scenario_status` 決定每個 scenario 負責什麼。慢的看 setup，快的看 hold，不用每個都全部檢查，可以省很多時間 :
```tcl
set_scenario_status <slow scenario> -setup true -hold false -leakage_power true -dynamic_power true
set_scenario_status <fast scenario> -setup false -hold true -leakage_power false -dynamic_power false
```

> [!NOTE]
> 這裡把功耗放在慢的 scenario，只是因為工具會在這裡最佳化功耗。電壓低，**算出來的功耗會偏低**，要看最差的功耗和 IR drop，要另外開一個 ff、高電壓、高溫的 scenario。

## VII. 檢查與存檔
```tcl
report_ref_lib
report_mode
report_pvt

save_block
save_block -as <library>:<block>.design
save_lib
```
`save_block` 把目前的 block 寫進硬碟，`save_block -as` 另存一份這個階段的備份，`save_lib` 再存整個 library。

| 檢查 | 正常的結果 | 不正常代表什麼 |
| :--- | :--- | :--- |
| log 裡的 `Error` | 沒有 | |
| `report_ref_lib` | 每個 ndm 都有開啟 | 路徑錯，或漏掉某一個 |
| `report_mode` | Scenario 都是 active | MCMM 沒有讀完 |
| `report_pvt` | 溫度、電壓都跟 corner 檔一樣 | SDC 把 corner 蓋掉，或沒有這個條件的 library |

`report_pvt` 是這一步最重要的檢查。它會列出**設定的條件**和**library 實際用的條件**，不一樣的話，工具會挑一個接近的來用，timing 就不準了。

> **以 TPU 為例**
>
> Netlist 有 26 個 top port、約 43 萬個 instance。這時候 `report_pvt` 會看到 26 顆訊號 pad 的 `VDDPST` 電壓不符，**這裡是正常的**，IO 的電源要到 02 畫電源網路時才接上。

## 附錄 : TPU 專案紀錄
### VDDPST 的電壓會被清掉
我們發現每次執行 `connect_pg_net`，IO 電壓都會不見，要重新設定。後面每一章只要出現 `connect_pg_net`，都會跟著這兩行 :
```tcl
set_voltage 1.62 -corners max -object_list VDDPST
set_voltage 1.98 -corners min -object_list VDDPST
```

### 可以忽略的 warning

| Warning | 原因 |
| :--- | :--- |
| `CSTR-011` | ICC2 不支援 `set_max_fanout`，會跳過這行 |
| `TLUP-035` | RC 檔太大，不會複製進 library，之後從原本的路徑讀 |
| `Redefining clock 'clk'` | 兩個 scenario 各讀一次同一份 SDC |

存成 `design_setup`。整個 01 的腳本在 `src/04_APR/script/01_design_setup.tcl`。
