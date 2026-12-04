# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho baseline COCO và toàn bộ các vòng huấn luyện `round0`, `round1`, `round2` với cấu hình chuẩn: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test từ 3 đoạn ghi `R04`, `R05`, `R06` (mỗi đoạn 10 ảnh), trong đó có 4 ảnh không chứa đối tượng nào đạt ngưỡng chiều cao ≥ 16 px (`d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`). Tổng cộng 94 box: `car` **79**, `truck` **7**, `pedestrian` **8**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng lệnh `python3 tools/al.py init --seed 42` để chọn 20 ảnh phân tầng đều trên toàn bộ 7 đoạn ghi của tập pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đồng thời bảo đảm các ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Cách chọn này tránh lặp bối cảnh liên tiếp, giúp tập huấn luyện khởi đầu phủ đa dạng điều kiện ánh sáng (ngược sáng, bóng râm, trời sáng), có đủ cả 3 lớp (`car` 33, `truck` 5, `pedestrian` 5; tổng 43 box) và bao gồm 4 ảnh nền trống (`d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`) để model học hạn chế nhận nhầm trên nền đường và nắp capo xe ghi hình.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Áp dụng nghiêm ngặt ngưỡng chiều cao tối thiểu ≥ 16 px trên ảnh gốc 480 × 300; các xe ở xa sát ranh giới dưới 16 px như ở `d19_035.jpg`, `d19_145.jpg`, `d19_184.jpg`, `d19_165.jpg`, `d19_022.jpg` đều bỏ nhất quán để không tạo nhiễu cho tập test và các vòng train.
  - Xe nhà di động / thùng cắm trại (RV/camper) đỗ trong khu dân cư bị che khuất phía sau xe khác (`d19_272.jpg`) và mảnh xe cắt sát mép ảnh quá hẹp không đủ đặc trưng phân biệt lớp (`d19_272.jpg` mép trái, `d19_180.jpg` mép phải) được bỏ qua.
  - Rơ-moóc khung lưới đen che khuất gần như hoàn toàn xe kéo phía trước (`d19_007.jpg`, `d19_047.jpg`, `d19_029.jpg`, `d19_286.jpg`, `d19_113.jpg`, `d19_119.jpg`, `d19_157.jpg`, `d19_167.jpg`) được bỏ nhất quán theo guideline; với xe tải thùng bị xe con che phần dưới (`d19_007.jpg`, `d19_047.jpg`, `d19_029.jpg`, `d19_113.jpg`, `d19_119.jpg`), box chỉ ôm đúng phần nhìn thấy phía trên nóc xe con (vẫn đạt ≥ 16 px).

## 2. Kết quả từng phase

Bảng số liệu từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`:

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.705 | 0.776 | 0.809 | 0.792 | 0.903 | 0.465 | 0.746 |
| round0 | 20 | 0.758 | 0.859 | 0.777 | 0.816 | 0.900 | 0.628 | 0.746 |
| round1 | 35 | 0.787 | 0.825 | 0.851 | 0.838 | 0.936 | 0.645 | 0.779 |
| round2 | 50 | 0.845 | 0.835 | 0.862 | 0.848 | 0.935 | 0.803 | 0.799 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Cả hai vòng đều đã duyệt đủ 100% số ảnh model chọn.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 52 / 10 / 0 / 8 / 10 | `d19_238.jpg` (uncertainty 0.8825): xe SUV bị cột đèn và người đi bộ cắt đôi nên box gợi ý chỉ ôm nửa trái, đồng thời sót xe trắng kế bên. `d19_286.jpg` (uncertainty 0.8236): model sinh hai box chồng nhau (`truck` và `car`) lên rơ-moóc khung lưới đen. `d19_093.jpg` (uncertainty 0.7765): nhận nhầm xe buýt thành `truck` và tạo box `truck` thừa phủ lên xe con bên trái. |
| round2 | 15 / 15 | 27 / 5 / 2 / 3 / 5 | `d19_119.jpg` (uncertainty 0.7308) và `d19_008.jpg` (uncertainty 0.5526): model phân vân ranh giới `car` và `truck`, gán nhầm xe tải dịch vụ có thùng dụng cụ (`d19_119.jpg`) và xe van giao hàng thân kín (`d19_008.jpg`) thành `car`. `d19_167.jpg` (uncertainty 0.6683): vẫn còn dự đoán nhầm `car` lên rơ-moóc khung lưới ở cự ly trung bình và bỏ sót xe tải thùng trắng bên trái. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với baseline YOLO26n COCO (`mAP50 = 0.705`, `Precision = 0.776`, `Recall = 0.809`, `F1 = 0.792`), sau 2 vòng active learning (50 ảnh train), `round2` tăng **+0.140** `mAP50` (lên `0.845`) và tăng **+0.056** `F1` (lên `0.848`, với `Precision = 0.835`, `Recall = 0.862`). Xét theo từng lớp ở `AP50`: `car` tăng từ `0.903` lên `0.935` (+0.032), `truck` tăng từ `0.465` lên `0.803` (+0.338), và `pedestrian` tăng từ `0.746` lên `0.799` (+0.053). Ngay từ `round0` (20 ảnh), precision tổng đã tăng mạnh (`0.776 -> 0.859`) vì model học loại bỏ nhiều lỗi nhận nhầm pickup thành `truck` và nắp capo/xe buýt, nhưng recall tạm giảm nhẹ (`0.809 -> 0.777`, riêng `truck` giảm từ `0.857` xuống `0.429`) do mới có 5 box `truck`. Sau khi bổ sung các mẫu khó ở `round1` và `round2`, cả recall (`0.777 -> 0.851 -> 0.862`) lẫn `mAP50` đều tăng liên tục qua từng vòng.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` tăng mạnh nhất (+0.338 AP50, từ `0.465` lên `0.803`). Nguyên nhân chính là sự lệch định nghĩa giữa COCO và guideline của bài: baseline COCO gán phần lớn xe bán tải (pickup) thành `truck` (tạo 9 FP ở baseline, precision chỉ `0.400`), trong khi guideline quy định pickup thùng chuẩn là `car`, còn van chở hàng thân kín và pickup gắn thùng dụng cụ chuyên dụng mới là `truck`. Ở `round2`, việc đổi lớp chính xác 2 ca biên (xe tải dịch vụ `d19_119.jpg`, van thân kín `d19_008.jpg`), thêm xe tải thùng `d19_167.jpg` và xóa rơ-moóc khung lưới giúp `AP50 truck` nhảy vọt từ `0.645` (round1) lên `0.803` (round2).
  - **Kém nhất (về điểm tuyệt đối):** `pedestrian` có AP50 thấp nhất ở `round2` (`0.799`, `Recall = 0.625`, `TP = 5`, `FP = 2`, `FN = 3`). Nguyên nhân là lớp này rất thưa dữ liệu trong cả pool lẫn tập train (tổng cộng chỉ có 13 box `pedestrian` trên 50 ảnh train: 5 ở vòng 0, 6 ở vòng 1, 2 ở vòng 2), trong khi bộ test chứa nhiều ca khó như người cúi người bốc hành lý hoặc bị cốp xe che khuất (`d19_266.jpg`), người mặc đồ tối trong bóng râm (`d19_042.jpg`) và người đang đạp xe phải bỏ (`d19_253.jpg`). Nếu xét mức tăng tuyệt đối so với baseline, `car` tăng ít nhất (+0.032) chủ yếu vì baseline COCO đã rất mạnh sẵn (`0.903`) và tiệm cận trần.
- **Lỗi theo ID ảnh (trên `round2`, đối chiếu `results/round2/test_predictions.csv`, `labels/test.xml` và `results/round2/preview.jpg`):**
  - **Ví dụ bỏ sót (FN):**
    - `d19_037.jpg`: bỏ sót xe bán tải trắng gắn giá ống hở đi ngang (`car`, tọa độ GT `[156.5, 120.5, 403.0, 211.0]`, cao 90.5 px) — không có dự đoán nào vượt ngưỡng `conf >= 0.25`. *Giả thuyết:* góc nhìn ngang cận cảnh toàn thân với tỷ lệ khung rất dài (`w=246.5, h=90.5`) kèm giá ống kim loại và rơ-moóc phía sau vừa hiếm gặp trong 50 ảnh train (chủ yếu góc nhìn từ sau/chéo), vừa tạo đặc trưng trung gian giữa `car` và `truck` làm độ tin cậy bị chia rẽ dưới 0.25.
    - `d19_266.jpg`: bỏ sót 2 người đi bộ (`pedestrian`, GT `[278.0, 143.7, 298.0, 188.9]` đang cúi vào cốp sau SUV và `[310.0, 138.1, 322.0, 154.9]` chỉ lộ đầu và thân trên sau cánh cốp). *Giả thuyết:* 13 box `pedestrian` trong tập train hầu hết là người đứng thẳng hoặc đi bộ trên vỉa hè/vạch qua đường, nên đầu phát hiện (`freeze=23`) chưa học được tư thế cúi gập người trên nền xe tối màu và trường hợp che khuất phần thân dưới.
  - **Ví dụ nhận nhầm (FP):**
    - `d19_184.jpg` (hiển thị trong `results/round2/preview.jpg`): nhận nhầm phần đuôi xe buýt/shuttle trắng bị cắt ở mép trái thành `truck` (`conf = 0.781`, tọa độ `[0.0, 130.9, 24.9, 168.0]`). *Giả thuyết:* vì xe buýt bị cắt mép chỉ lộ mảng thân phẳng màu trắng cao, hình dạng gần giống xe tải thùng; đồng thời 50 ảnh train chỉ có 2 khung hình chứa mẫu âm xe buýt (`d19_156.jpg`, `d19_093.jpg`), chưa đủ để model loại bỏ chắc chắn xe buýt cắt mép.
    - `d19_253.jpg` (hiển thị trong `results/round2/preview.jpg`): nhận nhầm người đang ngồi đạp xe đạp ở mép phải thành `pedestrian` (`conf = 0.597`, tọa độ `[439.9, 123.1, 465.5, 179.6]`). *Giả thuyết:* trọng số khởi tạo COCO dự đoán mọi người trên xe đạp là `person`, trong khi cả 50 ảnh train không có mẫu âm người đang đạp xe để dạy model ức chế trường hợp này theo guideline.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 (chọn phân tầng bằng `seed 42`) phân bố đều 2–3 ảnh/đoạn trên cả 7 đoạn ghi, có 4/20 ảnh hoàn toàn trống (20%) và mật độ trung bình chỉ **2.15 box/ảnh** (43 box / 20 ảnh), phản ánh tỷ lệ tự nhiên của đường phố gồm nhiều đoạn vắng.
  - Ngược lại, ảnh model chọn qua độ bất định tập trung mạnh vào các khung hình đông đúc, phức tạp hoặc nằm sát ranh giới quyết định: vòng 1 có **0/15 ảnh trống** và mật độ tăng hơn gấp đôi lên **4.67 box/ảnh** (70 box / 15 ảnh), tập trung vào các đoạn `R03`, `R07`, `R08` có nhiều xe đỗ xếp chồng, vật bị cột che (`d19_238.jpg`), xe buýt (`d19_093.jpg`), xe tải trong bóng râm (`d19_129.jpg`) và rơ-moóc khung lưới (`d19_286.jpg`). Sang vòng 2, mật độ giảm về **2.47 box/ảnh** (37 box / 15 ảnh, gồm 2 ảnh trống `d19_057.jpg`, `d19_061.jpg` từ cơ chế `max_empty=2` với điểm bất định 0.5) và nhắm rất trúng vào các ca nhập nhằng `car`/`truck` (`d19_008.jpg`, `d19_119.jpg`, `d19_167.jpg`). Nhờ vậy, số thao tác sửa pre-label cũng giảm rõ rệt từ 28 thao tác ở vòng 1 (chỉnh 10, thêm 8, xóa 10) xuống còn 15 thao tác ở vòng 2 (chỉnh 5, đổi lớp 2, thêm 3, xóa 5).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Quy mô mẫu theo lớp rất nhỏ, đặc biệt là `truck` (chỉ 7 box GT) và `pedestrian` (8 box GT): chỉ cần thay đổi đúng/sai **1 đối tượng** là Recall và AP50 của hai lớp này đã dao động khoảng 12–14 điểm phần trăm. Vì vậy, chênh lệch nhỏ (vài phần nghìn đến 1–2 phần trăm) giữa các vòng không mang ý nghĩa thống kê vững chắc.
  - Cả 30 ảnh chỉ đến từ 3 đoạn ghi ban ngày (`R04`, `R05`, `R06`), có tương quan về thời tiết, ánh sáng, loại phương tiện địa phương và góc đặt camera (cùng nắp capo xe ghi hình). Do đó, `mAP50 = 0.845` phản ánh khả năng thích nghi tốt trên miền dữ liệu tương tự, chưa chứng minh được độ tổng quát trong điều kiện trời tối, mưa, góc camera khác hoặc mật độ người đi bộ cao.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2 (`round2`, 50 ảnh train)** và giữ nguyên `selections/round3.txt` cùng `prelabels/round3.xml` do vòng 2 sinh ra. Lý do: đã hoàn thành trọn vẹn 2 vòng active learning theo yêu cầu, hiệu năng tăng mạnh và ổn định qua tất cả các vòng (`mAP50`: `0.705 -> 0.758 -> 0.787 -> 0.845`), chất lượng pre-label đã cải thiện rõ rệt (số lỗi cần sửa giảm gần một nửa so với vòng 1).
  - Nếu có thêm hai giờ, tôi sẽ: (1) tiếp tục duyệt và huấn luyện **vòng 3** (15 ảnh trong `selections/round3.txt`), đặc biệt chú ý kiểm soát các mẫu âm khó như xe buýt, rơ-moóc và người đạp xe cũng như bổ sung thêm ảnh chứa `pedestrian` bị che khuất/ngược sáng; (2) tách một tập validation cố định từ phần còn lại của pool (không chạm vào tập test) để thử nghiệm có kiểm soát giữa `yolo26n.pt` và `yolo26s.pt` hoặc giảm số lớp đóng băng từ `freeze=23` xuống sâu hơn khi số ảnh train vượt ngưỡng 65–80 ảnh.
