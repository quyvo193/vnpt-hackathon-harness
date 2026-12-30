# vharness — harness cho VNPT AI Hackathon 2026, Track 2

Harness điều khiển model của VNPT (`v-pro`, `v-swift`, `v-flash`) qua tool call để làm các task văn phòng trong container của bộ kit `track2` (Harbor 0.27.0).

## Kết quả vòng 1 (100 task public)

| Batch | Phiên bản | Điểm | Xong / hết giờ | Token |
|---|---|---|---|---|
| `b0001` | r9 | 81 | 91 / 9 | 30,1 triệu |
| `b0002` | r11 (commit này) | 90 | 97 / 3 | 26,6 triệu |

## Cấu trúc

- `vharness/agent.py` — lớp `VAgent` cho Harbor; chọn model, cấu hình theo loại task.
- `vharness/loop.py` — vòng điều khiển: mỗi bước một lượt gọi model, các mốc thời gian, mốc bắt buộc có output.
- `vharness/tools.py` — công cụ `run_shell`, `view_image`, `write_file`, `finish`; bộ nhớ ảnh theo hash.
- `vharness/screen.py` — công cụ `screen` cho task desktop (xdotool hoặc dịch vụ HTTP).
- `vharness/history.py` — ngữ cảnh gửi model, nén khi vượt ngân sách, giữ tóm tắt suy luận.
- `vharness/llm.py` — client gateway: giới hạn tốc độ, thử lại, chuyển model dự phòng.
- `vharness/reader.py` — chép ảnh thành chữ bằng lượt gọi phụ (tắt mặc định, chưa thử thật).
- `vharness/briefing.py`, `prompts.py`, `trajectory.py`, `contracts.py` — khảo sát môi trường, lời nhắc, ghi trajectory, kiểu dữ liệu và `Settings`.
- `tests/` — unit test (không gọi gateway, không cần docker).
- `scripts/summarize_job.py` — tóm tắt một thư mục job.

## Chạy

Cần bộ kit của ban tổ chức đã cài (`track2`, file `.env.team`). Trong các lệnh dưới, `<kit>` là thư mục gốc của kit và `<repo>` là thư mục này.

```bash
# unit test
cd <repo> && <kit>/.venv/bin/python -m unittest discover -s tests -t .

# chạy thử vài task
cd <kit> && PYTHONPATH=<repo> .venv/bin/track2 run -p tasks/public \
  -i d4.hoa-don-viet-tay.s0104 --agent-import-path vharness.agent:VAgent -n 1 \
  -o <repo>/jobs --job-name thu-1

# tóm tắt kết quả
python3 <repo>/scripts/summarize_job.py <repo>/jobs/thu-1

# batch đầy đủ (mỗi mã batch chỉ dùng và nộp một lần)
cd <kit> && PYTHONPATH=<repo> .venv/bin/track2 batch run --batch-id b0003 \
  --agent-import-path vharness.agent:VAgent -n 1 --ak fallback_model=v-flash
.venv/bin/track2 submit pack b0003 --harness-version <tên phiên bản>
```

Mọi trường của `Settings` (`vharness/contracts.py`) đổi được bằng `--ak tên=giá_trị`, ví dụ `--ak model=v-swift`, `--ak output_gate_sec=0`, `--ak transcribe_images=true`.

## Lưu ý

- Chạy `-n 1`: gateway giới hạn khoảng 60K token/phút cho mỗi key, chạy song song làm task hết giờ.
- Chạy job thật từ một bản sao đã đóng băng của mã nguồn (`PYTHONPATH=<bản sao>`), để sửa code không ảnh hưởng job đang chạy.
- Không đưa `.env.team`, API key hay thư mục `jobs/` vào git (đã có trong `.gitignore`).
- `v-swift` và `v-flash` gần ngang `v-pro` ở task không có desktop nhưng không làm được task desktop trong các lần thử; `v-pro` là model chính.
