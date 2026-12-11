# 数値回帰の参照値

- `refactor_golden.json`: 5807a74で保存した旧地図条件のPDR/PF出力。履歴として保持し、PDRの回帰は引き続きこの値を使う。
- `refactor_open_map_golden.json`: **同じ旧実装5807a74**を、全画素通行可能な3000×2000地図・起点(2050,400)・scale=.01で実行したPF出力。現在の実装から期待値を生成していない。

2026-10-24、実地図の変更とPF既定ノイズの更新が旧goldenテストへ混入していたため、
テストの地図とPF設定を固定した。設定は`tests/conftest.py`の`legacy_particle_profile`。
元のセンサー入力、seed=42、100粒子、固定peak検知は維持する。
歩幅の基準係数も旧値0.47（基準身長1.70m）へ固定し、製品の校正値変更から分離する。

切り分けでは旧実装も同じ合成地図で実行し、現在の固定プロファイル実行との軌跡差が
最大1.78e-15mである一方、旧地図の参照値とは最大約0.164m異なることを確認した。
このため既存の値を一括更新せず、旧地図の値を保存したまま、独立した自由空間の参照を追加した。
壁・地図制約の回帰は`test_pdr_regressions.py`等の専用地図テストで検証する。

参照の再生成は、旧コミットの`src/`を一時ディレクトリへ`git archive`で展開し、
その`src/`を`PYTHONPATH`へ指定して旧`rikka.analyze.pdr.run`を実行する。
各入力CSVを読み、合成地図と上記条件でPFを実行し、`trajectory.csv`、`step_lengths.csv`、
`step_headings.csv`（方位はラジアンへ変換）を保存する。製品ソースや旧参照値は上書きしない。
この参照は数値回帰用であり、測位精度の正解データではない。

2026-12-11、PF用方位列（`build_particle_motion_headings`）を通常PDRの確定方位
`selected_heading` に揃える変更に合わせ、`refactor_open_map_golden.json` の
PF 2件（軌跡と採用方位）だけを現在の実装から再生成した。旧実装は復号器が前進と
判定した歩でも生の横歩き候補から移動方位へ差し替えており、PFだけが歩き始めに
横へ逸れていた。地図・seed・粒子数・`legacy_particle_profile` は変更していない。
10歩直進の `10steps_stride_length_check_50cm-1` では直線からの最大横ずれが
0.318mから0.113mへ減り、`1m-1` はほぼ同じ（0.518m→0.526m）。歩幅の参照値は
変化していない。`source_commit` はこの2件のPF軌跡・採用方位以外の由来を示す。


入力CSVがないクリーンなcheckoutでは、Git履歴の元blobから不足分を準備できます。
既存ファイルは上書きせず、期待値も再生成しません。

```sh
# 過去のオブジェクトが必要。shallow cloneでは先に履歴を取得する。
uv run python agent/agent_prepare_test_inputs.py
uv run pytest
```

必要なblob IDは準備スクリプトに固定されています。入力は現在のgitignore対象なので、
テストのために復元した大容量CSVを再コミットする必要はありません。
