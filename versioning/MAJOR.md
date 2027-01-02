# MAJOR — Perubahan Besar / Breaking

Bagian **MAJOR** adalah angka pertama pada `MAJOR.MINOR.PATCH`.
Naikkan MAJOR jika perubahan membuat backend atau klien lama tidak kompatibel lagi dengan layanan ML.

```text
MAJOR.MINOR.PATCH
  ▲
  └── angka ini
```

## Nilai saat ini

| Item | Nilai |
|---|---|
| MAJOR | **1** |
| Contoh versi | `1.0.0` |
| Jika naik | `1.0.0` → `2.0.0` |

## Kapan MAJOR harus naik

1. Menghapus atau mengganti nama endpoint (misalnya `/predict` → `/v2/predict`).
2. Mengubah bentuk payload request/response yang dikonsumsi backend.
3. Menghapus atau mengganti field hasil prediksi yang sudah dipakai backend/mobile.
4. Mengubah arti label/kelas output sehingga hasil lama tidak sebanding.
5. Mengganti skema data latih/model yang mewajibkan backend mengirim format observasi baru.

## Yang wajib dilakukan saat MAJOR naik

- [ ] Reset MINOR dan PATCH ke `0`: `X.0.0`.
- [ ] Jalankan `pwsh versioning/bump.ps1 -Part major -Message "..."` agar branch rilis `X.0.0` dan tag `vX.0.0` dibuat dan diverifikasi.
