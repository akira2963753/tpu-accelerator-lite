# 進入 APR 前的準備
APR (Automatic Place and Route) 把合成出來的 netlist 變成可以製造的版圖。工具要知道三件事 : **有哪些 cell、怎麼接、要跑多快**。這一篇就是把這三種資料準備好。

使用的工具是 Synopsys IC Compiler II (ICC2)，製程是 16 nm FinFET。內文寫的是**任何專案都適用**的做法，指令裡的 `<...>` 要換成自己的值。實際的數字放在這樣的框裡，更細的紀錄在每一篇最後的附錄 :

> **以 TPU 為例**
>
> 我們的例子是一顆 32 × 32 的 weight-stationary TPU，用 TSMC 的教學製程 ADFP 16 nm，目標 1 GHz。裡面有 160 顆 SRAM、約 43 萬個 instance，封裝用 flip chip。

## 整體流程

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/apr_flow_dark.svg">
  <img src="figs/apr_flow.svg" alt="APR Flow">
</picture>

| 步驟 | 做什麼 | 主要的輸入 | 產出 |
| :--- | :--- | :--- | :--- |
| Synthesis | RTL 變成邏輯閘 | RTL, `.db`, SDC | Netlist, SDC |
| Prepare | 轉 library、整理約束 | `.db`, `.lef`, `.tf`, SDC | `.ndm`, 清理過的 SDC |
| [Design Setup](01_design_setup.md) | 全部讀進 ICC2 | Netlist, `.ndm`, `.upf`, RC 檔 | 第一個 block |
| [Design Planning](02_design_planning.md) | 決定大小、擺 macro、畫電源 | Pad 的順序 | Floorplan |
| [Placement](03_placement.md) | 擺 standard cell | | 合法的擺放 |
| [CTS](04_cts.md) | 長 clock tree | | 真的 clock 延遲 |
| [Route](05_route.md) | 把線畫出來 | Antenna rule | 沒有違反的繞線 |
| [DFM](06_dfm.md) | 補滿空隙 | Filler cell | 完整的 layout |
| [Dummy Fill](07_dummy_fill.md) | 補金屬密度 | Fill 的規則檔 | 最後的 GDS |
| [Sign-off](08_signoff.md) | 最後檢查 | DRC, LVS 規則檔 | 通過的報告 |

流程不是一直往前走的。後面發現問題常常要回到前面，**越晚發現，要重做的就越多**，所以每一步都要檢查完再往下。

## I. 準備 NDM
IC Compiler II 不直接吃 db 檔，而是用 ndm 當作 cell library，因此我們必須要把所有的 db 檔都轉成 ndm 檔，包括 stdcell、stdio 以及 sram。

合成只在乎 cell 有多快，所以 `.db` 就夠了。APR 還要知道 cell 長什麼樣子才擺得上去，因此 ndm 把 timing 和 physical 的資料放在一起，轉換時要準備三種檔案 :

| 檔案 | 提供什麼 |
| :--- | :--- |
| `.db` | Timing 和 power，每個 PVT corner 一個檔 |
| `.lef` | Cell 的外框、pin 的位置、不能繞線的區域 |
| `.tf` | Technology file，定義金屬層和 site |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/ndm_flow_dark.svg">
  <img src="figs/ndm_flow.svg" alt="From library files to an NDM">
</picture>

做好的 ndm 裡面，同一顆 cell 會有好幾種 **view**，每個步驟只拿自己需要的 :

| View | 內容 | 誰會用到 |
| :--- | :--- | :--- |
| Timing | 每個 corner 的延遲和功耗 | 算 timing 的時候 |
| Design | 從 `.lef` 讀進來的完整圖形 | 用來產生 frame |
| Frame | 簡化過的圖形，只留外框、pin 和不能繞線的地方 | 擺放和繞線 |

轉換用的工具是 **Library Manager (`lm_shell`)**，不是在 `icc2_shell` 裡面做。只要製程檔案沒有換，**這一步只需要做一次**。

### 兩種 Flow

| Flow | 怎麼做 | 什麼時候用 |
| :--- | :--- | :--- |
| `normal` | 自己讀檔、檢查、輸出，一次做一個 ndm | 只有一組 cell，例如 SRAM |
| `exploration` | 全部讀進來，工具自己分組，一次做好幾個 ndm | 檔案多，或是有些 cell 只有 `.lef` |

### Normal Flow
```tcl
create_workspace -flow normal -technology <tech.tf> <workspace>

read_db <各個 corner 的 .db>
read_lef <cell.lef>

check_workspace
commit_workspace -output <name>.ndm

report_lib <name>.ndm
```
1. **建立 workspace** : 一個暫時的工作區，先放好 technology file，後面讀的東西都會放進來。
2. **讀檔** : 要用到的 corner **全部都要讀**。少讀一個，那個 corner 在 APR 就沒有 timing 可以用。
3. **`check_workspace`** : 比對 `.db` 和 `.lef` 裡的 cell 和 pin 有沒有對上，同時產生 frame view。
4. **`commit_workspace`** : 檢查過了才真的寫出 ndm。
5. **`report_lib`** : 打開來看一次，確認 cell 和 corner 都在。

> **以 TPU 為例**
>
> SRAM 用的就是這個 flow，整支 `sram_db2ndm.tcl` 照抄如下 :
> ```tcl
> set TECH_FILE "N16ADFP_APR_ICC2_11M.10a.tf"
>
> set DB_FILES [list \
>     "N16ADFP_SRAM_ff0p88v0p88v125c_100a.db" \
>     "N16ADFP_SRAM_ff0p88v0p88vm40c_100a.db" \
>     "N16ADFP_SRAM_ss0p72v0p72v125c_100a.db" \
>     "N16ADFP_SRAM_ss0p72v0p72vm40c_100a.db" \
>     "N16ADFP_SRAM_tt0p8v0p8v25c_100a.db"]
>
> set LEF_FILE "N16ADFP_SRAM_100a.lef"
>
> create_workspace -flow normal -technology $TECH_FILE SRAM_WORKSPACE
>
> read_db $DB_FILES
> read_lef $LEF_FILE
>
> check_workspace
>
> commit_workspace -output "./sram.ndm"
>
> report_lib ./sram.ndm
> ```
> 檔名都沒有路徑，所以要先把 `.tf`、`.lef` 和 5 個 `.db` 複製到同一個資料夾。

### Exploration Flow
```tcl
# 1. 建立 workspace
create_workspace -scale_factor <n> -flow exploration -technology <tech.tf> <workspace>

# 2. 設定每一層的方向和 site
set_attribute [get_layers <直的那幾層>] routing_direction vertical
set_attribute [get_layers <橫的那幾層>] routing_direction horizontal
set_attribute [get_layers M1] track_offset <offset>
set_attribute [get_site_defs <site>] is_default true
set_attribute [get_site_defs <site>] symmetry Y

# 3. 讀檔
read_db { ... }
read_lef -convert_sites {{<lef 的 site> <tf 的 site>}} { ... }

# 4. 分組，看一下分得對不對
report_workspace
group_libs
write_workspace -file <script.tcl>

# 5. 每一組都檢查並輸出
process_workspaces -check_options "-allow_missing"
remove_workspace
```
1. **`-scale_factor`** : 長度的精度，也就是 1 µm 要切成幾格。跟檔案裡用的精度不合，讀檔時會[報錯](https://edaboard.com/threads/help-with-synopsys-ic-compiler-ii-error-input-file-has-different-precision-length.370158)。
2. **方向和 site** : 跟 [01_design_setup.md](01_design_setup.md) 的 V 是同一組設定，**兩邊要一樣**。
3. **`-convert_sites`** : `.lef` 和 technology file 的 site 名稱不一樣時，要換成同一個，cell 才擺得上 row。
4. **`group_libs`** : 把同一組 cell 的不同 corner 分在一起，之後一組就是一個 ndm。只有 `.lef` 的 cell 會自己一組。`write_workspace` 會把每一組的做法寫成腳本，之後想單獨重做某一個，可以拿來改。
5. **`process_workspaces`** : 對每一組做 check 和 commit，等於 normal flow 的最後兩步。`-allow_missing` 是 `.db` 和 `.lef` 沒有完全對上時，還是繼續做。

> [!NOTE]
> 只有 `.lef` 沒有 `.db` 的 cell (例如 bump，它只是一塊金屬)，會被放進名稱有 `physical_only` 的 ndm。建立 library 時不要漏掉。

> **以 TPU 為例**
>
> Standard cell 和 IO 用的是這個 flow，整支 `create_ndm_stdcell.tcl` 照抄如下。前面有 `#` 的都沒有執行，跟這個設計無關 :
> ```tcl
> if !{[file exists "export_creation"]} {file mkdir "export_creation"}
> if !{[file exists "icc2_cell_lib"]} {file mkdir "icc2_cell_lib"}
>
> set_app_options -as_user_default -name lib.workspace.group_libs_naming_strategies -value "common_prefix common_suffix common_prefix_and_common_suffix first_logical_lib_name"
>
> create_workspace -scale_factor 10000 -flow exploration -technology N16ADFP_APR_ICC2_11M.10a_addPW.tf ADFP_stdCell
>
> ### BEGIN_COMMAND from tech_only.tcl
> set_attribute [get_layers {M1 M3 M5 M7 M9 M11} -quiet] routing_direction vertical
> set_attribute [get_layers M1 -quiet] track_offset 0.045
> set_attribute [get_layers {M3 M5 M7 M9 M11} -quiet] track_offset 0
> set_attribute [get_layers {M2 M4 M6 M8 M10 AP} -quiet] routing_direction horizontal
> set_attribute [get_layers {M2 M4 M6 M8 M10 AP} -quiet] track_offset 0
> set_attribute [get_site_defs] is_default false
> set_attribute [get_site_defs unit] is_default true
> set_attribute [get_site_defs unit] symmetry Y
> ### END_COMMAND from tech_only.tcl
>
> ### BEGIN_COMMAND from read_logic.tcl
> set_app_options -as_user_default -name lib.logic_model.require_same_opt_attrs -value false
> set_app_options -as_user_default -name lib.logic_model.use_db_rail_names -value true
> set_app_options -as_user_default -name lib.logic_model.auto_remove_timing_only_designs -value true
>
> read_db {
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/CCS/N16ADFP_StdCellff0p88v125c_ccs.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/CCS/N16ADFP_StdCellff0p88vm40c_ccs.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/CCS/N16ADFP_StdCellss0p72v125c_ccs.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/CCS/N16ADFP_StdCellss0p72vm40c_ccs.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/CCS/N16ADFP_StdCelltt0p8v25c_ccs.db
> }
>
> #read_lib {
> #}
>
>
> read_lef -convert_sites {{core unit}} -cell_boundary by_cell_size {
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdcell/N16ADFP_StdCell/LEF/lef/N16ADFP_StdCell.lef
> }
>
> #== FOR FLIP CHIP ===
> #set DBYTE_pins "BP_DAT8 BP_DAT7 BP_DAT6 BP_DAT5 BP_DAT4 VDD VDDQ VSS"
> #foreach pin $DBYTE_pins {
> #        set_attribute [get_lib_pins */dwc_ddrphydbyte_top_ns/$pin] is_pad true
> #            set_attribute [get_lib_pins */dwc_ddrphydbyte_top_ew/$pin] is_pad true
> #}
> #============
>
> #set_app_options -as_user_default  -name lib.physical_model.block_all -value false
> #set_app_options -as_user_default  -name lib.physical_model.convert_metal_blockage_to_zero_spacing -value {{M3 0 all} {M4 0 all} {M5 0 all} {M6 0 all} {M7 0 all} {M8 0 all}}
>
>
>
> set_app_options -as_user_default -name file.gds.port_type_map -value {{power VDD} {ground VSS}}
> set_app_options -as_user_default -name file.gds.text_layer_map -value {}
>
> report_workspace
> group_libs
> #set_attribute -objects [get_lib_pins */ANTENNA*/A] -name is_diode -value true
>
> report_app_options > ./export_creation/ADFP_exploration_report_app_options.rep
> write_workspace -file ./export_creation/ADFP_exploration_write_workspace.tcl
> process_workspaces -check_options "-allow_missing"
> remove_workspace
> sh mv *.ndm icc2_cell_lib
> exit
> ```
> `create_ndm_stdio.tcl` 只有三個地方不一樣 :
>
> | 位置 | StdCell | StdIO |
> | :--- | :--- | :--- |
> | Workspace 名稱 | `ADFP_stdCell` | `ADFP_stdIO` |
> | `read_db` | StdCell 的 5 個 `.db` (CCS) | StdIO 的 5 個 `.db` (NLDM) |
> | `read_lef` | StdCell 的 `.lef` | StdIO **和 BondPad** 的 `.lef` |
>
> <details>
> <summary>展開 create_ndm_stdio.tcl</summary>
>
> ```tcl
> if !{[file exists "export_creation"]} {file mkdir "export_creation"}
> if !{[file exists "icc2_cell_lib"]} {file mkdir "icc2_cell_lib"}
>
> set_app_options -as_user_default -name lib.workspace.group_libs_naming_strategies -value "common_prefix common_suffix common_prefix_and_common_suffix first_logical_lib_name"
>
> create_workspace -scale_factor 10000 -flow exploration -technology N16ADFP_APR_ICC2_11M.10a_addPW.tf ADFP_stdIO
>
> ### BEGIN_COMMAND from tech_only.tcl
> set_attribute [get_layers {M1 M3 M5 M7 M9 M11} -quiet] routing_direction vertical
> set_attribute [get_layers M1 -quiet] track_offset 0.045
> set_attribute [get_layers {M3 M5 M7 M9 M11} -quiet] track_offset 0
> set_attribute [get_layers {M2 M4 M6 M8 M10 AP} -quiet] routing_direction horizontal
> set_attribute [get_layers {M2 M4 M6 M8 M10 AP} -quiet] track_offset 0
> set_attribute [get_site_defs] is_default false
> set_attribute [get_site_defs unit] is_default true
> set_attribute [get_site_defs unit] symmetry Y
> ### END_COMMAND from tech_only.tcl
>
> ### BEGIN_COMMAND from read_logic.tcl
> set_app_options -as_user_default -name lib.logic_model.require_same_opt_attrs -value false
> set_app_options -as_user_default -name lib.logic_model.use_db_rail_names -value true
> set_app_options -as_user_default -name lib.logic_model.auto_remove_timing_only_designs -value true
>
> read_db {
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/NLDM/N16ADFP_StdIOff0p88v1p98v125c.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/NLDM/N16ADFP_StdIOff0p88v1p98vm40c.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/NLDM/N16ADFP_StdIOss0p72v1p62v125c.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/NLDM/N16ADFP_StdIOss0p72v1p62vm40c.db
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/NLDM/N16ADFP_StdIOtt0p8v1p8v25c.db
> }
>
> #read_lib {
> #}
>
>
> read_lef -convert_sites {{core unit}} -cell_boundary by_cell_size {
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/stdio/N16ADFP_StdIO/LEF/N16ADFP_StdIO.lef
> /usr/cad/ADFP/Executable_Package/Collaterals/IP/bondpad/N16ADFP_BondPad/LEF/N16ADFP_BondPad.lef
> }
>
> #== FOR FLIP CHIP ===
> #set DBYTE_pins "BP_DAT8 BP_DAT7 BP_DAT6 BP_DAT5 BP_DAT4 VDD VDDQ VSS"
> #foreach pin $DBYTE_pins {
> #        set_attribute [get_lib_pins */dwc_ddrphydbyte_top_ns/$pin] is_pad true
> #            set_attribute [get_lib_pins */dwc_ddrphydbyte_top_ew/$pin] is_pad true
> #}
> #============
>
> #set_app_options -as_user_default  -name lib.physical_model.block_all -value false
> #set_app_options -as_user_default  -name lib.physical_model.convert_metal_blockage_to_zero_spacing -value {{M3 0 all} {M4 0 all} {M5 0 all} {M6 0 all} {M7 0 all} {M8 0 all}}
>
>
>
> set_app_options -as_user_default -name file.gds.port_type_map -value {{power VDD} {ground VSS}}
> set_app_options -as_user_default -name file.gds.text_layer_map -value {}
>
> report_workspace
> group_libs
> #set_attribute -objects [get_lib_pins */ANTENNA*/A] -name is_diode -value true
>
> report_app_options > ./export_creation/ADFP_exploration_report_app_options.rep
> write_workspace -file ./export_creation/ADFP_exploration_write_workspace.tcl
> process_workspaces -check_options "-allow_missing"
> remove_workspace
> sh mv *.ndm icc2_cell_lib
> exit
> ```
>
> </details>
>
> 腳本裡還有一些額外的設定。除了 `-scale_factor`，其他是**照名稱判斷的**，我沒有找到公開的說明，要確認可以在 `lm_shell` 裡用 `man` 查 :
>
> | 設定 | 應該是做什麼 |
> | :--- | :--- |
> | `-scale_factor 10000` | 1 µm 切成 10000 格，最小單位 0.0001 µm |
> | `-cell_boundary by_cell_size` | Cell 的外框直接用 `.lef` 裡寫的大小 |
> | `group_libs_naming_strategies` | 分組之後 ndm 要怎麼取名，例如用檔名共同的開頭 |
> | `require_same_opt_attrs false` | 不要求每個 corner 的最佳化屬性都一樣 |
> | `use_db_rail_names true` | 電源的名稱用 `.db` 裡面寫的 |
> | `auto_remove_timing_only_designs true` | 只有 timing、沒有 `.lef` 的 cell 自動拿掉 |
> | `file.gds.*` | 讀 GDS 才會用到，這裡讀的是 `.lef` |

### 檢查結果
在 `lm_shell` 裡 `source` 腳本，跑完看 log :

| 看什麼 | 正常的結果 |
| :--- | :--- |
| `Error` | 沒有 |
| `Workspace check succeeded!` | 每一個 ndm 都有一次 |
| `workspaces processed successfully` | 成功的數量等於全部的數量，例如 `2/2` |
| 產生的 `.ndm` | 數量和名稱都對，包括 `physical_only` 那個 |

> **以 TPU 為例**
>
> 三支腳本得到四個 ndm，都讀 5 個 corner 的 `.db` (ss 和 ff 各有 125°C 和 -40°C，再加上 tt 25°C) :
>
> | 資料夾 | 腳本 | 產生的 ndm |
> | :--- | :--- | :--- |
> | `db2ndm` | `create_ndm_stdcell.tcl` | `N16ADFP_StdCell.ndm` |
> | `db2ndm` | `create_ndm_stdio.tcl` | `N16ADFP_StdIO.ndm`, `ADFP_stdIO_physical_only.ndm` |
> | `sram2ndm` | `sram_db2ndm.tcl` | `sram.ndm` |
>
> 執行的順序，`exit` 已經寫在前兩支腳本的最後一行 :
> ```bash
> cd ~/Desktop/tpu/db2ndm
> lm_shell                          # 裡面打 source create_ndm_stdcell.tcl
> lm_shell                          # 裡面打 source create_ndm_stdio.tcl
> cd ../sram2ndm
> lm_shell                          # 裡面打 source sram_db2ndm.tcl，最後自己 exit
> ```

## II. IO Pad
合成出來的 design 只有 core。Core 的電壓低、驅動力小，不能直接接到晶片外面，所以每個訊號都要經過一顆 IO pad，負責三件事 :
- **電壓轉換** : Core 用低電壓，外面用高電壓。
- **驅動力** : 要推得動封裝和電路板上的負載。
- **ESD 保護** : 擋住靜電，不讓它打壞裡面的電路。

一顆雙向的 pad 通常有這些腳，接法決定它是輸入還是輸出 :

| Pin | 意思 | 當輸入 | 當輸出 |
| :---: | :--- | :---: | :---: |
| `PAD` | 晶片外部的接點 | 外面進來 | 送到外面 |
| `C` | 送進 core 的資料 | 接 core | 不接 |
| `I` | Core 送出來的資料 | 0 | 接 core |
| `IE` | Input enable | 1 | 0 |
| `OEN` | Output enable (active low) | 1 | 0 |

包 pad 有兩種做法，第一種是把 IO pad 包裝好後跟著 design 一起拿去合成，第二種則是在合成後的 netlist 上，直接包上 IO pad。第一種的好處是合成時就看得到 pad 的延遲。

> **以 TPU 為例**
>
> ADFP 只有 `PDCDG_V` 和 `PDCDG_H` 兩種 pad。看到 V 就代表這個 pad 要放在上下，H 則是放在左右兩側，整個流程都是這個邏輯。TPU 用的是第一種做法 :
> ```verilog
> // Input Pad
> PDCDG_H ipad (
>     .I(1'b0),
>     .IE(1'b1),
>     .OEN(1'b1),
>     .PAD(data_i),
>     .C(ioc_data_i)
> );
>
> // Output Pad
> PDCDG_H opad (
>     .I(ioc_data_o),
>     .IE(1'b0),
>     .OEN(1'b0),
>     .PAD(data_o),
>     .C()
> );
> ```

## III. 準備 Netlist 與 SDC
Netlist 直接用合成的輸出。SDC 則要整理過，因為有些約束只在合成階段成立。

> [!WARNING]
> **Netlist 和 SDC 要來自同一次合成。** 重新合成後兩個檔案要一起換，只換一個的話 port 或 cell 名稱可能對不上。

### 要拿掉的約束

| 指令 | 為什麼要拿掉 |
| :--- | :--- |
| `set_operating_conditions` | APR 的電壓和溫度由每個 corner 設定，留著會把 corner 的值蓋掉，**而且不會報錯** |
| `set_wire_load_model` | 合成時不知道線多長才用猜的，APR 有真的位置可以算 |
| `set_ideal_network`, `set_dont_touch_network` | 合成時沒有 clock tree，才把 clock 當理想。留著的話工具不會去長 clock tree |
| `set_fix_hold` | 要不要修 hold，由 scenario 決定 |

### 要保留的約束

| 指令 | 意思 |
| :--- | :--- |
| `create_clock` | Clock 的週期 |
| `set_input_delay` | 訊號進晶片之前，外面已經用掉多少時間 |
| `set_output_delay` | 訊號出晶片之後，外面還需要多少時間 |
| `set_input_transition` | 輸入訊號的上升下降有多慢 |
| `set_load` | 輸出要推多大的負載 |
| `group_path` | 把 IO 路徑分開最佳化 |

`set_input_delay` 和 `set_output_delay` 是在**分時間** : 一個 cycle 由晶片內外一起用，外面分走越多，裡面剩下的就越少。包了 pad 之後特別要注意，因為輸出 pad 自己就很慢。

> [!NOTE]
> **包了 pad 之後，IO 的環境也要跟著改**
>
> 輸入的外面是電路板或另一顆晶片，所以用 `set_input_transition`，不要再用 core 的 cell 當 `set_driving_cell`。輸出的 `set_load` 也不能用晶片內部那種很小的電容。

> **以 TPU 為例**
>
> 這次的 SDC 只有 `set_operating_conditions` 和 clk 的 `set_ideal_network` 要拿掉，用 `sed` 直接產生 :
> ```bash
> sed -e 9,12d -e /ideal_net/d ../02_SYN/Netlist/CHIP_syn.sdc > mcmm/CHIP.sdc
> ```
> `9,12d` 是我們這份 SDC 裡的行號，換專案要先打開檔案確認。保留的值 :
>
> | Constraint | 值 |
> | :--- | :---: |
> | `create_clock` | 1 ns |
> | `set_input_delay` / `set_output_delay` | 0.4 ns |
> | `set_input_transition` | data 0.2 ns，clk 0.1 ns |
> | `set_load` | 1 pF |
>
> Setup uncertainty 在每個階段的值 : 合成 0.20、寫出 SDC 0.10、placement 0.14、CTS 之後 0.10 ns。

## IV. 準備 MCMM
晶片在不同的條件下都要能動，所以工具會同時看好幾種情況，叫做 **MCMM** (Multi-Corner Multi-Mode) :
- **Corner** : 一組 PVT 加上 RC 條件。慢的通常是 ss、低電壓、高溫、RC worst，快的相反。
- **Mode** : 晶片的工作模式，例如正常運作、測試模式，每個 mode 有自己的 SDC。
- **Scenario** : 一個 mode 配一個 corner。最少要有兩個，慢的看 setup、快的看 hold。

> [!NOTE]
> **真的要下線的晶片，會看更多 corner**
>
> - **Setup** : 電壓很低的時候，低溫反而可能比高溫慢，叫做 **temperature inversion**，所以低溫的慢 corner 也要看。
> - **Hold** : 每個 corner 的 skew 都不一樣，所以慢的 corner 也可能有 hold 違反，RC 也要 worst 和 best 都看。

要準備的檔案通常分成四個 :

| 檔案 | 內容 |
| :--- | :--- |
| `mcmm.tcl` | 建立 mode, corner, scenario，再依序讀入下面三個檔 |
| `corner_<slow>.tcl` | 慢 corner 的電壓、溫度、RC、derate |
| `corner_<fast>.tcl` | 快 corner 的電壓、溫度、RC、derate |
| `.sdc` | 上一節清理過的 SDC |

一個 corner 檔大概長這樣 :
```tcl
set_parasitic_parameters -early_spec <rc> -late_spec <rc>
set_temperature <temp>
set_process_number 1
set_voltage <voltage> -object_list <supply net>
set_timing_derate -early <value> -cell_delay -net_delay
```
最後一行的 **derate** 是用來處理 **OCV** (On-Chip Variation)。Corner 假設整顆晶片都一樣快，但是同一顆晶片的不同位置也會有快有慢，所以要把其中一邊算得悲觀一點 :
- **慢 corner 看 setup** : 用 `-early` 把 capture clock 的延遲乘上小於 1 的值，讓它早到。
- **快 corner 看 hold** : 用 `-late` 把 capture clock 的延遲乘上大於 1 的值，讓它晚到。

> **以 TPU 為例**
>
> | | `max` | `min` |
> | :--- | :---: | :---: |
> | Core / IO 電壓 | 0.72 / 1.62 V | 0.88 / 1.98 V |
> | 溫度 | 125 °C | -40 °C |
> | RC | `rcworst` | `rcbest` |
> | Derate | early 0.95 | late 1.05 |
>
> 檔案在 `src/04_APR/mcmm/`。IO 電壓不在 corner 檔裡，是 02 的 `pns.tcl` 才設定的。

## V. 準備 IO Constraint
IO constraint 決定每顆 pad 放在哪一邊、順序是什麼。除了訊號 pad，還有兩種電源 pad 要自己加 :

| Pad | 供電給誰 | 電壓 |
| :--- | :--- | :--- |
| Core power pad | 晶片內部的 core | 低 |
| IO power pad | IO pad 和 ESD 電路 | 高 |

### Core Power Pad 要幾組 ?
由 design 的功耗來決定 :
```
需要的電流 = 功耗 ÷ core 電壓
Pad 的數量 = 需要的電流 × 餘裕 ÷ 每顆 pad 能承受的電流
```
功耗可以用 Design Compiler 搭配 saif 檔得到較為準確的值，再往上抓 1 ~ 1.5 倍的餘裕；每顆 pad 能承受的電流，在 pad 的文件裡可以找到。

舉個例子，假設功耗 0.8 W、電壓 0.8 V，電流就是 1 A。餘裕抓 1.5 倍，每顆 pad 可以走 50 mA，就需要 30 顆 VDD，VSS 也要一樣多。這也是大晶片會用 flip chip 的原因 : 四個邊放不下這麼多 pad，改用整面的 bump 供電。

### IO Power Pad 要幾組 ?
根據 https://yodalee.me/2025/05/aprmaterial/ 給的建議，IO pad、core power pad 以及 IO power pad 應各佔三分之一。它有提到這是相對穩定的方法，確保信號不會有問題。

這個比例適合當作**沒有資料時的起點**。真正決定數量的是有多少輸出會同時切換 (SSO, Simultaneous Switching Output)、外面的負載多大，還有 pad 文件的規定。

### 怎麼擺
- Power pad 要**平均且交錯**，四個邊盡量一樣多，避免有地方離電源太遠。
- Clock 的兩邊盡量放 VDD / VSS 或安靜的訊號夾住，避免別的訊號干擾。
- Clock pad 放在到各處都不會太遠的位置，CTS 才好做。
- 同一組 bus 放在一起，而且靠近使用它的電路。

擺放的順序寫在一個檔案裡，一邊一段 :
```tcl
ioring.left
{{order_only}
<pad 1>
<pad 2>
...
}
;
```
`order_only` 表示只管順序，確切的位置由工具決定。**四邊是順時針排的** : 左邊由下往上、上面由左往右、右邊由上往下、下面由右往左。

> **以 TPU 為例**
>
> 在 ADFP 中，一顆 core power pad 就包含一組 VDD / VSS，跟成熟製程要分開放不一樣。我們一開始規劃 8 組，最後用 **6 組 core power pad** (上下各 3 顆) 加 **4 組 IO power pad** (四邊各 1 顆)，core 主要靠 bump 直接供電 :
> ```tcl
> create_cell {core_power1 core_power2 core_power3 core_power4 core_power5 core_power6} N16ADFP_StdIO/PVDD1CDGM_V
> create_cell {io_power1 io_power3} N16ADFP_StdIO/PVDD2CDGM_H
> create_cell {io_power2 io_power4} N16ADFP_StdIO/PVDD2CDGM_V
> ```
> Clock 和 reset 放在左邊最前面。完整的順序在 `src/04_APR/CHIP.io`。

## VI. 開始之前的檢查

| 要有的東西 | 怎麼確認 |
| :--- | :--- |
| 每一種 cell 的 ndm | 包含只有 physical 的 |
| 合成後的 netlist | 合成的 timing 是用**慢 corner** 算的，而且有過 |
| 清理過的 SDC | 沒有上面要拿掉的指令 |
| UPF | 每一組電源都有定義 |
| MCMM 的檔案 | 至少一個 setup 和一個 hold 的 scenario |
| IO constraint | Pad 名稱跟 netlist 一樣 |

> [!WARNING]
> **合成一定要確認用的是哪個 corner**
>
> DC 的 `target_library` 如果同時放了快和慢的 library，它可能會用到快的那個，合成看起來過了，到 APR 才大量違反。打開合成的 timing report，看上面寫的 library 名稱最準。

## 附錄 : TPU 專案紀錄
### 每個步驟需要的檔案
編號是 `src/04_APR/script/` 裡腳本的編號，`tcl/` 是 `script/tcl/`。

| Step | 需要的檔案 | 產出 |
| :--- | :--- | :--- |
| SYN Synthesis | RTL, `syn16.tcl`, StdCell / IO / SRAM 的 `.db` | `CHIP_syn.v`, `CHIP_syn.sdc` |
| 00 Prepare | `CHIP_syn.v`, `CHIP_syn.sdc`, 製程的 `.db`, `.lef`, `.tf` | `CHIP.v`, `mcmm/CHIP.sdc`, `NDM/` |
| 01 Design Setup | `NDM/`, `.tf`, `CHIP.v`, `CHIP.upf`, `.nxtgrd` (worst, best), `mcmm/` | `design_setup` |
| 02 Design Planning | `CHIP.io`, `tcl/` 的 `create_corner_pad`, `create_power_pad`, `macro_app_options`, `place_macros`, `macro_place.txt`, `create_boundary_cells`, `create_tap_cells`, `pns`, `pg_fix` | `die_init`, `before_pns`, `design_planning` |
| 03 Placement | `tcl/` 的 `add_tie` | `place_opt`, `placement` |
| 04 CTS | `tcl/` 的 `cts_setup`, `cts_app_options`, `m2_rail`, `pg_fix`, `pg_bump` | `cts`, `cts_m2`, `cts_pg` |
| 05 Route | Antenna rule `.tcl`, `tcl/` 的 `route_app_options`, `bump_signal`, `bump_power_pad`, `eco` | `rt_auto`, `ropt1` ~ `ropt8`, `route` |
| 06 DFM | `tcl/` 的 `create_fillers`, `signoff_fix`, `add_io_text_adfp` (只在 server 上) | `dfm` |
| 07 Stream Out | GDS layer map, StdCell / IO / SRAM / BondPad 的 GDS | `CHIP.gds` |
| 10 Dummy Fill | `CHIP.gds`, FEOL / BEOL dummy 規則檔, `fix_feol.py`, `merge_fill.py` | `CHIP_F1.gds`, `icv/b1/BEOL.gds` |
| STA Timing with Fill | `icv/b1/BEOL.gds`, `tcl/` 的 `read_fill` | setup, hold 都要 0 違反 |
| 08 Write Outputs | 時序乾淨的 block | `CHIP_pr.v`, `CHIP_pr_lvs.v`, `CHIP_pr.sdf` |
| DRC, Antenna | `CHIP_F1.gds`, DRC 和 Antenna 規則檔 (`10_fill_drc.sh`) | `icv/d1`, `icv/a1` |
| LVS | `CHIP_F1.gds`, `CHIP_pr_lvs.v`, 各 IP 的 SPICE, LVS 規則檔 (`09_lvs.sh`) | `icv/lvs3`, `icv/lvs4` |
| Post-sim | `CHIP_pr.v`, `CHIP_pr.sdf`, 各 IP 的 Verilog model, testbench (`05_POST/`) | 模擬 log |

### 工作資料夾
在 server 的 `Desktop/tpu/` 底下，新開一個 APR 資料夾，跑 01 之前要有這些東西 :

| 檔案 / 資料夾 | 從哪裡來 |
| :--- | :--- |
| `CHIP.v` | `02_SYN/Netlist/CHIP_syn.v`，約 50 MB |
| `CHIP.upf`, `CHIP.io` | repo 的 `src/04_APR/` |
| `mcmm/CHIP.sdc` | 用上面的 `sed` 產生 |
| `mcmm/` 的其他三個檔 | repo 的 `src/04_APR/mcmm/` |
| `NDM/` | 從 `db2ndm/icc2_cell_lib` 和 `sram2ndm` 複製，ndm 是資料夾，要用 `cp -r` |
| `script/` | repo 的 `src/04_APR/script` |

> [!WARNING]
> **兩個 CHIP.v 不要搞混。** `01_RTL/CHIP.v` 只有 7 KB，是 RTL 的頂層。APR 要用的是合成後那份 50 MB 的 `CHIP_syn.v`，只是改了名字。

### 轉 NDM 的細節
- StdCell 和 StdIO 的 `.lef` 裡 site 叫 `core`，technology file 裡叫 `unit`，所以是 `-convert_sites {{core unit}}`。
- 用的 `.tf` 是 `db2ndm` 裡的 `_addPW` 版本，跟 01 `create_lib` 用的不是同一個檔案。
- `lm_output.txt` 每次執行都會重寫，stdcell 跑完要先看過，再跑 stdio。
- 腳本最後用 `sh mv *.ndm icc2_cell_lib` 把結果搬進去。要重跑的話，先把裡面同名的舊 ndm 移走，不然 `mv` 會失敗，留下來的還是舊的。
- 可以忽略的訊息 : `LMUI-009` (physical only 的那一組不支援 `-allow_missing`)、`EMS-040` (蓋掉上一次的檢查紀錄)。
- 四個 ndm 做好之後，用 `cp -r` 複製到 APR 資料夾的 `NDM/`。

### Server 檔案路徑
所有製程相關的檔案都在這個資料夾底下，以下的表格用 `$COL` 代替 :
```tcl
set COL /usr/cad/ADFP/Executable_Package/Collaterals
```

#### Technology (`$COL/Tech`)

| 用途 | 路徑 (`$COL/Tech/...`) | 哪一步用 |
| :--- | :--- | :---: |
| Technology file | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf` | 01 |
| RC (worst) | `RC/N16ADFP_STARRC/N16ADFP_STARRC_worst.nxtgrd` | 01 |
| RC (best) | `RC/N16ADFP_STARRC/N16ADFP_STARRC_best.nxtgrd` | 01 |
| Antenna rule | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M_Antenna.10a.tcl` | 05 |
| GDS layer map | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_Gdsout_11M.10a.map` | 07 |
| Dummy (FEOL) | `DUMMY/N16ADFP_Dummy_ICV/FEOL/Dummy_FEOL_ICV_16nm_ADFP_FFP.10a.encrypt` | 10 |
| Dummy (BEOL) | `DUMMY/N16ADFP_Dummy_ICV/BEOL/Dummy_BEOL_ICV_16nm_ADFP_FFP.10a.encrypt` | 10 |
| DRC | `DRC/N16ADFP_DRC_ICV/LOGIC_TopMr_DRC/N16ADFP_DRC_ICV_11M.11_1a.encrypt` | 10 |
| Antenna DRC | `DRC/N16ADFP_DRC_ICV/ANTENNA_DRC/N16ADFP_DRC_ICV_11M_ANT.11_1a.encrypt` | 10 |
| LVS | `LVS/N16ADFP_LVS_ICV/MAIN_DECK/N16ADFP_LVS_ICV` | 09 |
| LVS 附屬檔 | `LVS/N16ADFP_LVS_ICV/` 的 `source.added`, `unit.cdl`, `MAIN_DECK/DFM/` | 09 |

#### IP (`$COL/IP`)

| IP | 用途 | 路徑 (`$COL/IP/...`) | 哪一步用 |
| :---: | :--- | :--- | :---: |
| StdCell | Timing (.db, CCS) | `stdcell/N16ADFP_StdCell/CCS/` | 合成, 轉 ndm |
| | Verilog model | `stdcell/N16ADFP_StdCell/VERILOG/N16ADFP_StdCell.v` | Gate-sim, Post-sim |
| | LEF | `stdcell/N16ADFP_StdCell/LEF/lef/N16ADFP_StdCell.lef` | 轉 ndm |
| | GDS | `stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds` | 07 |
| | SPICE | `stdcell/N16ADFP_StdCell/SPICE/` | 09 |
| IO pad | Timing (.db, NLDM) | `stdio/N16ADFP_StdIO/NLDM/` | 合成, 轉 ndm |
| | Verilog model | `stdio/N16ADFP_StdIO/VERILOG/N16ADFP_StdIO.v` | Gate-sim, Post-sim |
| | LEF | `stdio/N16ADFP_StdIO/LEF/N16ADFP_StdIO.lef` | 轉 ndm |
| | GDS | `stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds` | 07 |
| | SPICE | `stdio/N16ADFP_StdIO/SPICE/` | 09 |
| SRAM | Timing (.db, NLDM) | `sram/N16ADFP_SRAM/NLDM/` | 合成, 轉 ndm |
| | Verilog model | `sram/N16ADFP_SRAM/VERILOG/N16ADFP_SRAM_100a.v` | Gate-sim, Post-sim |
| | LEF | `sram/N16ADFP_SRAM/LEF/N16ADFP_SRAM_100a.lef` | 轉 ndm |
| | GDS | `sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds` | 07 |
| | SPICE | `sram/N16ADFP_SRAM/SPICE/` | 09 |
| Bond pad | LEF (bump 用的 cell) | `bondpad/N16ADFP_BondPad/LEF/N16ADFP_BondPad.lef` | 轉 ndm |
| | GDS | `bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds` | 07 |

DesignWare 的模擬檔不在 `$COL`，在 `/usr/cad/synopsys/synthesis/cur/dw/sim_ver/`。

#### Project (`~/Desktop/tpu`)

| 資料夾 | 內容 |
| :--- | :--- |
| `00_TESTBED` | `PATTERN.sv`, `TESTBED.sv`, `makefile` |
| `01_RTL` | RTL，在這裡跑 `01_run` |
| `02_SYN` | 合成，`Netlist/` 有 `CHIP_syn.v`, `CHIP_syn.sdc`, `CHIP_syn.sdf`，`Report/` 是報告 |
| `03_GATE` | Gate-sim，跑 `03_run` |
| `04_APRv2` | **最新的 APR**，library `CHIP`，最後的 block 是 `fill3`，GDS 是 `CHIP_F3.gds` |
| `04_APR` | 舊版 (`CHIP_R4`)，bump 間距沒過 DRC，留著對照 |
| `05_POST` | Post-sim，跑 `05_run` |
| `db2ndm` | 轉 StdCell 和 StdIO 的 ndm，結果在 `icc2_cell_lib/` |
| `sram2ndm` | 轉 SRAM 的 ndm |

> [!WARNING]
> **ICV 要在 tcsh 裡跑。** `icv` 的路徑只設在 tcsh，在 bash 會出現 `icv: command not found`。先打 `tcsh` 再跑 `10_fill_drc.sh` 和 `09_lvs.sh`。
