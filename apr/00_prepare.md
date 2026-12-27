# 進入 APR 前的準備
## I. Prepare ndm
在先進製程中，IC Compiler II 不在吃 db 檔，而是改成 ndm 檔，因此我們必須要把所有的 db 檔都轉成 ndm 檔，包括 stdcell、stdio 以及 sram。

---
## II. IO Pad
對我們合成完的 design 進行 IO Pad 的包裝，而在 ADFP 中，我們只會有下面兩種 IO Pad (1) PDCDG_V (2) PDCDG_H，基本上來說，只要我們看到 V 就代表了這個 pin 要放在上下，而 H 則是放在左右兩側，整個流程中都是固定這樣的邏輯。
- I : core 送到 output pad 的資料
- IE : Input Enable 
- OEN : Output Enable (active low)
- PAD : chip 外部的 pin
- C : Input pad 送進 core 的資料
```verilog
// Input Pad
PDCDG_H ipad (
	.I(1'b0),
	.IE(1'b1),
	.OEN(1'b1),
	.PAD(data_i),
	.C(ioc_data_i)
);

// Ouput Pad
PDCDG_H opad (
	.I(ioc_data_o),
	.IE(1'b0),
	.OEN(1'b0),
	.PAD(data_0),
	.C()
);
```

然後這裡有兩種做法，第一種是我們把 IO Pad 包裝好後跟著 design 一起拿去合成，第二種方法則是在 design 合成後的 netlist 上，直接包上 IO Pad。

---
## III. Prepare the netlist and sdc file 
準備好合成後的 verilog 檔案，並加入上述提到的 IO Pad 包裝即可。至於 sdc 的話我們需要進去把一些只適用於 design compiler 階段的 constraint 註解掉，像是以下這些指令都需要註解掉
- `set_operating_conditions`
- `set_wire_load_model`
- `set_dont_touch_network`
- `set_ideal_network`
- `set_fix_hold`


---
## IV. Multi-Corner Multi Mode



---
## V. 準備 IO Constraint
IO Constraint 包含了整個外部的 IO Pad、Core Power Pad 以及 IO Power Pad 的擺放位置，Core Power Pad 是 chip 內部 core 的供電 pad (0.8V)，而 IO Power Pad 則是 chip 外部 IO Pad 或是 ESD 的供電 Pad (1.8V)，因此在這一步我們除了要決定擺放的位置，還要決定 Core Power Pad 以及 IO Power Pad 共需要幾組才夠。

### Core Power Pad 要幾組 ? 
由於 Core Power Pad 是供給內部 core 的，所以當然要按照 design 的 power 來做決定，相對容易的流程是我們可以透過 Design Compiler 搭配 saif 檔的方式，得到較為準確的功耗值，當然我們可以在向上推估個 1 ~ 1.5 倍的餘裕空間。接著在 Pad 的文件裡，能找到 VDD/VSS Pad 所能承受的電流或是功率，用這樣去算所需的 VDD/VSS 對數，而在 ADFP 中與成熟製程不同的是一組 power 就代表一組 VDD / VSS 了。

### IO Power Pad 要幾組 ?
根據 https://yodalee.me/2025/05/aprmaterial/ 給的建議 IO Pad Core Power Pad 以及 IO Power Pad 應要各三分之一，當然它有提到這是相對穩定的方法，確保信號不會有問題。

而決定好後，可以先撰寫 `create_power_pad.tcl` 如下所示 : 
```tcl
create_cell {core_power1 core_power2 core_power5 core_power6} N16ADFP_StdIO/PVDD1CDGM_H
create_cell {core_power3 core_power4 core_power7 core_power8} N16ADFP_StdIO/PVDD1CDGM_V
create_cell {io_power1 io_power3} N16ADFP_StdIO/PVDD2CDGM_H
create_cell {io_power2 io_power4} N16ADFP_StdIO/PVDD2CDGM_V
```

### 如何擺放與撰寫 CHIP.io
決定好 Pad 的數目後，接下來我們就可以來撰寫擺放的位置，通常我們會希望 Power Pad 的擺放要平均且交錯，避免出現離電源太遠而缺乏供電的問題，並且四個邊要盡量平均，然後在 clock 的兩邊盡量放上 VDD VSS 夾住，避免有其他訊號跑進來干擾 clock，並且 clock 擺放的位置也要盡量在最短的路徑上，這樣 CTS 才會好做 (可以未來再回來調整)，`CHIP.io` 的撰寫如下所示。

```Tcl
ioring.left
{{order_only}
core_power1
ipad_clk
ipad_rst_n
io_power1
ipad_host_type_0
ipad_host_type_1
ipad_host_valid
core_power2
ipad_host_out_ready
ipad_host_data_i_0
}
;

ioring.top
{{order_only}
core_power3
ipad_host_data_i_1
ipad_host_data_i_2
io_power2
ipad_host_data_i_3
ipad_host_data_i_4
core_power4
ipad_host_data_i_5
ipad_host_data_i_6
ipad_host_data_i_7
}
;

ioring.right
{{order_only}
core_power5
opad_host_data_o_0
opad_host_data_o_1
io_power3
opad_host_data_o_2
core_power6
opad_host_data_o_3
opad_host_data_o_4
opad_host_data_o_5
}
;

ioring.bottom
{{order_only}
core_power7
opad_host_data_o_6
opad_host_data_o_7
io_power4
opad_host_ready
opad_host_out_valid
core_power8
opad_busy
opad_done
}
;
```

