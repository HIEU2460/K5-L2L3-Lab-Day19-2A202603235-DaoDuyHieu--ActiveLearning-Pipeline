# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ nguyên cho `baseline`, `round0`, `round1`, `round2`; cấu hình train cố định 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp:** `30` ảnh test (từ 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng `89` box gồm `car`: `74`, `truck`: `6`, `pedestrian`: `9`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh từ `data/pool/images/`, phân bố đều trên 7 đoạn ghi (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2) và bảo đảm các ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Cách chọn này giúp tập train ban đầu đa dạng bối cảnh, góc chiếu và mật độ giao thông, tránh chọn các khung hình liên tiếp gần như trùng lặp.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Đối với cụm xe kéo/rơ-moóc lưới đen phục vụ làm vườn nhìn từ phía sau (`d19_007.jpg`, `d19_028.jpg`, `d19_047.jpg` ở vòng 0; `d19_060.jpg`, `d19_127.jpg`, `d19_228.jpg`, `d19_230.jpg` ở vòng 1; `d19_051.jpg`, `d19_125.jpg`, `d19_157.jpg` ở vòng 2) và xe bán tải lắp khung giá chở đồ cao hơn cabin (`d19_037.jpg` ở test, `d19_159.jpg` ở vòng 2), gán nhất quán lớp `truck`.
  - Xe van giao hàng thân kín không cửa kính sau (`d19_086.jpg`, `d19_129.jpg`, `d19_008.jpg`) gán `truck`; van gia đình/minivan có kính dọc thân (`d19_093.jpg`, `d19_192.jpg`, `d19_207.jpg`) gán `car`.
  - Xe bị thân cây chia đôi phần nhìn thấy (`d19_288.jpg`, xe tải trắng vùng `x=67..122`) gộp một box bao phủ hai phần nhìn thấy; xe buýt (`d19_093.jpg`) và đối tượng cao dưới `16 px` được loại bỏ nhất quán khi soát ảnh pool.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.783 | 0.765 | 0.843 | 0.802 | 0.872 | 0.707 | 0.769 |
| round0 | 20 | 0.880 | 0.848 | 0.876 | 0.862 | 0.893 | 0.933 | 0.816 |
| round1 | 35 | 0.820 | 0.832 | 0.888 | 0.859 | 0.914 | 0.758 | 0.787 |
| round2 | 50 | 0.831 | 0.808 | 0.899 | 0.851 | 0.931 | 0.774 | 0.787 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 2 / 4 / 15 / 8 | `d19_091.jpg` (`uncertainty = 0.9579`): tạo thêm box `truck` lớn bao cả tán cây trên chiếc SUV ở mép phải; `d19_129.jpg` (`0.9287`): dãy xe đỗ ngược sáng chồng lên nhau làm model bỏ sót xe van/xe tải bên trái và hatchback đỏ; `d19_093.jpg` (`0.9033`): nhận nhầm xe buýt thành `truck` và lưỡng lự giữa `car`/`truck` ở mép trái. |
| round2 | 15 / 15 | 36 / 1 / 3 / 5 / 7 | `d19_271.jpg` (`uncertainty = 0.9154`): nhiều xe đỗ san sát dưới bóng cây che khuất nhau; `d19_133.jpg` (`0.5460`): chỉ khoanh phần cản dưới của xe tải hộp trắng thành `car`; `d19_225.jpg` (`0.5126`): nhận nhầm bụi cây/cọc bên lề thành `car`; cùng 2 ảnh 0-box `d19_048.jpg`, `d19_061.jpg` (`0.5000`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Tất cả các vòng sau khi train (`round0`: `0.880`, `round1`: `0.820`, `round2`: `0.831`) đều vượt `baseline` (`0.783`) về `mAP50` và `F1` (`0.851–0.862` so với `0.802`). Đáng chú ý, `Recall` tổng thể tăng đều qua từng vòng (`0.843 → 0.876 → 0.888 → 0.899`), cho thấy model phát hiện ngày càng đầy đủ các đối tượng trên bộ test khi dữ liệu tăng từ `0` lên `50` ảnh. Trên từng lớp, `round2` cải thiện `car` từ `0.872` lên `0.931`, `truck` từ `0.707` lên `0.774` (tuy thấp hơn đỉnh `0.933` ở `round0`), và `pedestrian` từ `0.769` lên `0.787` (đỉnh `0.816` ở `round0`).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất và ổn định nhất:** `car` (`AP50` tăng liên tục `0.872 → 0.893 → 0.914 → 0.931`, `TP` tăng từ `63` lên `69`, `FN` giảm từ `11` xuống `5`). Nguyên nhân là `car` chiếm đa số trong cả dữ liệu train (`26 + 54 + 36 = 116` box) lẫn test (`74` box), và các vòng active learning bổ sung nhiều ca xe đỗ ngược sáng, che khuất một phần giúp đầu phát hiện học ranh giới sát hơn.
  - **Biến động / kém ổn định nhất:** `truck` (`0.707 → 0.933 → 0.758 → 0.774`) và `pedestrian` (`0.769 → 0.816 → 0.787 → 0.787`). Với `truck`, `round2` đạt `recall = 1.000` (`6/6` GT) nhưng `fp = 6` khiến `precision` tụt xuống `0.500` — các mẫu van, rơ-moóc tối màu và xe tải ở `round1`–`round2` làm model nhạy quá mức với các khối hộp tối ven đường. Với `pedestrian`, hai vòng active learning bổ sung rất ít mẫu người (`6` box ở `round1`, `2` box ở `round2`), nên `recall` ở `round2` chỉ đạt `5/9` (`0.556`, `fn = 4`).
- **Lỗi theo ID ảnh (trên kết quả `round2`):**
  - **Bỏ sót (FN):** `d19_266.jpg` — ảnh test có `4` `pedestrian` đứng quanh cốp xe đen mở hậu (`279..299`, `312..322`, `326..341`, `346..362`) và chiếc xe đen mở cốp (`254..321`), nhưng `round2` chỉ bắt được 2 người (`345..365` conf `0.67` và `326..339` conf `0.40`), bỏ sót người đang cúi vào cốp (`279..299`), người bị che một phần (`312..322`) và xe mở cốp. *Giả thuyết:* Tư thế cúi gập làm biến dạng hình dáng người đứng thẳng và chồng lấn trực tiếp với cửa cốp xe mở, trong khi số mẫu `pedestrian` ít và `freeze=23` khiến head khó tách cụm người đứng sát nhau. Ngoài ra, ở `d19_084.jpg`, hai xe buýt (`2..107` và `237..380`) từng được gán `car` khi chốt bộ test bị model bỏ qua sau khi train thêm các ảnh pool đã xóa nhãn xe buýt (như `d19_093.jpg`).
  - **Nhận nhầm (FP):** `d19_267.jpg` — ảnh test không có đối tượng nào (`0` GT box) nhưng `round2` dự đoán nhầm `truck` (`384..454, 149..211`, conf `0.60`) vào cụm thùng rác đen xếp hàng bên lề đường. *Giả thuyết:* Model quen với các rơ-moóc lưới tối màu ở lề đường trong tập train nên nhầm khối hình hộp tối màu có bánh xe nhỏ và viền sáng phía dưới thành `truck`. (Ngoài ra ở `d19_253.jpg`, model còn dự đoán `pedestrian` conf `0.52` lên người đang đạp xe ở mép phải dù guideline loại người đang đi xe đạp).
- **Khác biệt giữa ảnh model chọn và ảnh vòng 0 tự chọn:** Vòng 0 chọn đều theo 7 đoạn ghi nên có nhiều khung hình đường thoáng, ít chồng lấn (4/20 ảnh không có box, trung bình `2.0` box/ảnh). Ngược lại, chiến lược bất định ở `round1` và `round2` tập trung vào các đoạn ghi đông xe và nhiều tình huống nhập nhằng (`R07`, `R03`, `R08`, `R01` chiếm `13/15` ảnh vòng 1 và `14/15` ảnh vòng 2): mật độ box cao hơn (`4.8` box/ảnh ở `round1`, `3.0` box/ảnh ở `round2`), nhiều ca xe đỗ thành hàng che khuất, ngược sáng, vật cắt mép ảnh, và chủ đích lấy 2 ảnh 0-box (`d19_048.jpg`, `d19_061.jpg`) để model học phân biệt nền đường trống với biển báo/hòm thư.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi:** Chỉ có `30` ảnh thuộc `3` đoạn ghi (`R04`, `R05`, `R06`) với phân bố lớp rất lệch (`74` `car` nhưng chỉ `6` `truck` và `9` `pedestrian`). Vì mẫu test của `truck` và `pedestrian` quá nhỏ, chỉ 1–2 ca ngoại lệ (như 1 FP thùng rác ở `d19_267.jpg` hay khác biệt quy ước xe buýt ở `d19_084.jpg`) đã làm `AP50` và `Precision` dao động mạnh, đồng thời 3 đoạn ghi chưa đại diện cho điều kiện đêm, mưa hay đường cao tốc.
- **Điểm dừng và hướng làm tiếp nếu có thêm hai giờ:** Tôi dừng ở **vòng 2** (tổng `50` ảnh train đã duyệt đủ, giữ `selections/round3.txt` và `prelabels/round3.xml` theo hướng dẫn nộp bài) vì đã hoàn tất hai vòng active learning bắt buộc và `recall` tăng đều lên `0.899` trong khi `mAP50` ổn định quanh `0.82–0.83`. Nếu có thêm 2 giờ, tôi sẽ: (1) soát nhãn và train tiếp `round3` (`15` ảnh đã chọn) để giảm FP của `truck` trên các vật tối bên lề đường, (2) tìm thêm ảnh có `pedestrian` ở tư thế cúi/che khuất hoặc người đi bộ gần xe đỗ trong pool để cải thiện `recall` của `pedestrian`, và (3) làm một nhánh thí nghiệm riêng (không dùng điểm test để chỉnh cấu hình báo cáo chuẩn) thử tăng ảnh có hard negative (xe đạp, xe buýt, thùng rác) để giảm FP.
