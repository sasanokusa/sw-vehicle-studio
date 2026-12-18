# Stormworks Vehicle Studio (`swstudio`)

AI（テキストLLM / 3D・画像認識対応AI）および人間が、Stormworksのビークルを**ゼロから設計・構造検証・ネイティブXMLコンパイル・2D/3Dプレビュー**できるローカル専用ツールキットです。

> **重要（アセット非同梱・ローカル専用ポリシー）**
> 本ツールキットには Stormworks のゲームデータ（`rom/data/definitions/*.xml`、`rom/meshes/*.mesh` 等）を**一切同梱しません**。
> 実行時にローカルPC上の Stormworks インストールディレクトリを自動検出して直接読み込みます。Stormworks がインストールされていないPCでは明確なエラー（`StormworksNotFoundError`）を出力して停止します。

---

## 主な機能

1. **AIに優しいビークル記述形式（SWVS v1: YAML / JSON）**
   - `box`（`hollow` / `walls` / `exclude` / `exclude_boxes`）、`line`（`auto_orient`）、`points` マクロによる高密度な構造記述
   - 行列 `r` を直接書かずに済む可読な向き指定（`local_y`/`local_z`、`facing`/`up`、`rot`、`mirror_x` 左右対称自動反転）
   - ポート名による配線（`seat.axis_2 -> ecu.ws`）および電気デイジーチェーン配線（`wires.electric`）
   - 宣言的な単一Luaマイコン自動生成（`microprocessors:`）および既存マイコンXMLのインポート（`import_xml`）
2. **マルチブロック機能バリデーター（動かない構造を警告・エラー出力）**
   - **モジュラーエンジン**: クランク軸クラスタ解析、シリンダごとのマニホールド到達性（孤立シリンダ検出）、ベルト補機の回転アライメント検証（`alignment_required` による90度ズレ検出）、燃料タンク・吸気・排気・冷却ラジエータ配管チェック、スロットル/スタータ未配線警告、動力出力有無チェック
   - **ジェットエンジン**: `<jet_engine_connections_prev/next>` 有向グラフ検証、逆向き・ミスアライメント検出、必須ステージ欠損（Intake → Compressor → Combustion Chamber → Turbine）、ステージ順序違反、燃料配管チェック
   - **配管・流体・RPS**: 直接ポート種別不一致（Fluid ↔ Power）、ポート塞ぎ（`PORT_BLOCKED`）、ユニバーサル配管のFluid/RPS混在通知
   - **マルチボディ（ピボット・タレット・ヒンジ・スライダー）**: `child_name` / `voxel_location_child` の欠損・同一ボディ固着エラー
   - **ジオメトリ・電気・ロジック・武装**: ボクセル重複、浮遊ブロック塊、バッテリ未接続、リンク切れ・入出力逆転・二重駆動、武装バレル口径不一致、Lua 8192文字制限
   - 3D総質量・重心（CoM）・バウンディングボックス算出
3. **ネイティブ Stormworks XML コンパイラ & 逆インポート**
   - `data_version="3"` のネイティブ `.xml` を出力し、`--install` で `%APPDATA%/Stormworks/data/vehicles/` に直接配置可能
   - 既存 `.xml` ビークルを SWVS JSON に逆変換（`import-xml`）して AI で編集・診断可能
4. **2D / 3D プレビュー機能（人間確認 & 画像認識AIセルフチェック用）**
   - **2D設計図 (`blueprint_2d.png`)**: 上面・右側面・背面三面図 + 諸元/CoM/エラーピン一覧
   - **断面スライス図 (`slice_<axis>.png`)**: 指定軸・指定段（または自動重要断面）のボクセル格子と2文字パーツコード（`CK`/`CY`/`AM`/`FM`/`EM`/`CM`/`P` 等）
   - **3Dマルチアングル画像 (`view_3d.png`)**: ローカル Stormworks の実 `.mesh`（タイヤ含む）を使った4視点レンダリング（前方斜視・後方斜視・俯瞰・**X-Ray内部透過カットアウェイ**＋配線・CoM・診断ピン）
   - **オフライン対話3Dビューア (`viewer_3d.html`)**: 外部CDNゼロの単一HTML5ファイル（WebGL + Canvas2D自動フォールバック）。ドラッグ回転・ズーム・パン・Category/Paint/Body切替・X-Ray透過・配線表示・診断クリックフォーカス対応
5. **60 Hz 物理・推進系・Lua 複合シミュレーター (`swstudio.physics` / `sim` / `calibrate`)**
   - ローカルの `rom/data/realtime_values/general_debug.txt` を直接読み込み、Stormworks 固有の 60 Hz 固定ステップ・重力 `10 m/s²`・Kerner 表面圧力/負圧空力ドラッグ（`15→50 m/s` 高速ドラッグ壁 8x ランプ含む）・翼揚力/動翼・誘導フィン（`solid_rocket_*_fins`）を 6-DOF 剛体モデルで再現
   - **固体ロケット**（段積み燃焼・質量減少）、**モジュラー/従来ディーゼル**（AFR 13.6 燃焼曲線・クラッチ・4WD牽引・冷却/115℃過熱）、**ジェットエンジン**（5段有向スプール・推力・スポイラー）、**スチーム**（ボイラー 8.5 bar・ピストン 10 RPS 上限・コンデンサ過熱蒸気ロック）を実機と同等挙動で再現
   - **60 Hz Lua マイコン実機コシミュレーション**: `lupa` により `<microprocessor_definition>` 内の Lua・Composite Write(40/41)・Composite Read(31/29)・`physics_sensor`（17ch）・`radar_advanced_missile` 等を 0-tick 誤差で実行
   - **Stormworks HTTP 実機キャリブレーション (`calibrate`)**: `server.httpGet` を使った専用アドオン（`swstudio_calibrator`, port `28561` / 既存 `claude_range`, port `28461` 互換）で実機テレメトリを取得し、標準/厳格許容誤差（`ToleranceSpec.standard()` / `strict()`）に対する検証・係数調整が可能
   - **サンプルVLS誘導ミサイル (`examples/vls_missile_system.yaml`)**: 射程 2 km 以上（3.5 km まで誘導命中確認）・1.5 km 車両目標への垂直発射（VLS）直撃（CPA `0.08 m`、移動目標・横風・GPS誤差補正対応）を実証済み

---

## 動作要件

- **ローカルPCに Stormworks がインストールされていること**（Steam自動検出、または環境変数 `STORMWORKS_DIR` / `--sw-dir` 指定）
- Python 3.10+ および `numpy`, `matplotlib`, `pyyaml`, `jsonschema`

---

## クイックスタート

`sw_vehicle_studio` ディレクトリで実行します。

```powershell
# 1. ローカル Stormworks インストール環境チェック（アセット非同梱確認）
python -m swstudio doctor

# 2. ローカルパーツカタログ検索 & 詳細仕様確認（759パーツ対応）
python -m swstudio catalog search "modular engine"
python -m swstudio catalog info modular_engine_drive_belt

# 3. SWVS YAML から検証・XMLコンパイル・2D/3Dプレビュー一括生成
python -m swstudio build examples/sample_modular_car.yaml `
  --out examples/out_car/SWVS_Rover_Mk1.xml `
  --preview-dir examples/out_car `
  --slice y:0,1,2 --strict

# 4. 既存 Stormworks XML の診断 & 2D/3Dプレビュー生成
python -m swstudio preview "$env:APPDATA\Stormworks\data\vehicles\40mm bofos Moving FCS.xml" `
  --out-dir examples/out_bofors

# 5. 壊れたマルチブロックの警告・エラーデモを確認
python -m swstudio preview examples/sample_broken_engines.yaml `
  --out-dir examples/out_broken --slice y:1,2

# 6. 既存 XML を AI 編集用 SWVS JSON に逆変換
python -m swstudio import-xml "$env:APPDATA\Stormworks\data\vehicles\40mm bofos Moving FCS.xml" `
  --out examples/bofors_imported.json

# 7. 60 Hz 物理 + Lua 複合シミュレーション（VLS 1.5km 標的射撃 + テレメトリPNG + 3D軌道HTML）
python -m swstudio sim examples/vls_missile_system.yaml `
  --body missile --pos 0,3,0 --target 0,1.5,1500 --duration 25 --stop-on-impact `
  --set-input 0.05:hp_b.launched=true --out-dir examples/out_vls

# 8. 実機 Stormworks HTTP キャリブレーション用アドオン導入 & 接続待機
python -m swstudio calibrate --install-addon --port 28561
```

Stormworks のビークルフォルダへ直接インストールする場合は `build` に `--install` を追加します。

---

## ドキュメント（人間 & AI エージェント向け）

- **[AI Authoring Guide (`docs/AI_AUTHORING_GUIDE.md`)](docs/AI_AUTHORING_GUIDE.md)**: 他のテキストAIや3D・画像認識対応AIがゼロからStormworksビークルを設計・構築・視覚検品・自己修正するための完全ガイド
- **[SWVS v1 Format Reference (`docs/SWVS_SCHEMA.md`)](docs/SWVS_SCHEMA.md)**: SWVS YAML/JSON 全仕様リファレンス
- **[JSON Schema (`schemas/swvs_v1.schema.json`)](schemas/swvs_v1.schema.json)**: 自動バリデーション用 JSON Schema

---

## ディレクトリ構成

```text
sw_vehicle_studio/
├── README.md
├── schemas/
│   └── swvs_v1.schema.json        # SWVS v1 JSON Schema
├── docs/
│   ├── AI_AUTHORING_GUIDE.md      # AI（LLM / Vision / 3D AI）向け構築マニュアル
│   └── SWVS_SCHEMA.md             # SWVS v1 フォーマット詳細仕様
├── examples/
│   ├── sample_modular_car.yaml    # ゼロから構築した動く4WDモジュラーエンジン車（0 Error / 0 Warning）
│   ├── vls_missile_system.yaml    # 射程2km+ 垂直発射VLS誘導ミサイルシステム（1.5km/2.4km/3.5km直撃実証）
│   ├── cal_straight_rocket.yaml   # 直線弾道キャリブレーション用ロケット
│   └── sample_broken_engines.yaml # マルチブロック異常検出デモ（エンジン/ジェット/ピボット/武装）
├── swstudio/
│   ├── locator.py                 # ローカル Stormworks 検出（未導入時はエラー終了）
│   ├── orientation.py             # Stormworks 座標系・回転行列 r・反転フラグ t 演算
│   ├── definitions.py             # ローカル definitions XML & バイナリ .mesh パーサー
│   ├── model.py                   # 統一中間表現（VehicleModel IR）
│   ├── compiler.py                # SWVS <-> Stormworks XML コンパイラ & 逆インポータ
│   ├── validator.py               # マルチブロック・配管・電気・ロジック・武装検証エンジン
│   ├── preview2d.py               # 2D三面図・断面スライスPNGレンダラー
│   ├── preview3d.py               # 3DマルチビューPNG + オフラインWebGL HTMLビューア
│   ├── physics/                   # 60 Hz 6-DOF物理・空力・推進・Lua実行・HTTPキャリブレーション
│   │   ├── constants.py           # general_debug.txt読込・キャリブ係数・標準/厳格許容誤差
│   │   ├── rigid_body.py          # 6-DOF剛体・3x3慣性テンソル・17ch physics_sensor
│   │   ├── aero.py                # Kerner表面ドラッグ・高速ドラッグ壁・翼/動翼/誘導フィン
│   │   ├── propulsion.py          # 固体ロケット・ディーゼル・ジェット・スチーム・車輪/ペラ
│   │   ├── lua_runtime.py         # lupaによる60Hzマイコン/Lua/レーダー複合実行エンジン
│   │   ├── simulator.py           # 統合シミュレーター・テレメトリPNG・3D軌道リプレイHTML
│   │   └── calibrate.py           # Stormworks HTTPテレメトリブリッジ & 許容誤差比較
│   └── cli.py / __main__.py       # CLI エントリポイント
└── tests/
    └── test_swstudio.py           # 自動テストスイート（21項目：非同梱・往復変換・物理・VLS合格基準）
```
