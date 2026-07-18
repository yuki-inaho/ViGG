# LLMオンボーディングサマリー

> この資料は、新任LLMエージェントがViGGに参加する際の初期資料です。公開リポジトリ
> だけで再現できる情報を扱い、ローカルデータ・認証情報・利用者固有のパスは記録しません。

## 1. プロジェクト概要と目的

- **プロジェクト名称・領域:** ViGG — Visual-Geometric Mutual Guidanceを用いるRGB-D点群登録。
- **最終成果物:** 2視点RGB-D入力から、sourceカメラ座標系をtargetカメラ座標系へ写す
  剛体変換と対応点を推定するPython実装。評価用の3DMatch/ScanNetおよびKITTI経路を含む。
- **ビジネス背景・価値:** 画像特徴と3D特徴を相互に利用し、視覚対応だけ・幾何特徴だけの
  手法より頑健なRGB-D位置合わせを目指す。
- **現時点の進捗サマリ:** 基本評価経路は `test.py` / `test_KITTI.py` にある。CUDA 11.8向け
  の再現手順、FCGF配布障害の公式fallback、VGGT priorを使う逐次RGB-D登録は
  `docs/RGBD_VGGT_PRIOR.md` に文書化されている。

## 2. クリティカルな要求・制約

- `ViGG.align` の変換はsource RGBカメラ座標系からtarget RGBカメラ座標系への変換として
  扱う。変換方向・行列の約束を変更しない。
- RGB-Dの画素座標、RGBカメラ内部パラメータ、深度スケール（既定で1000）は整合させる。
  幅・高さを取り違えない。
- GPU依存パッケージはPyTorchのCUDA版と一致させる。CUDA 11.7用wheelとCUDA 11.8用wheelを
  同一環境に混在させない。
- 学習済み重み、データセット、生成PLY/NPZ、仮想環境、ローカル絶対パス、認証情報は
  コミットしない。

## 3. 参照すべき合意済み資料

| 種別 | ファイル/リンク | 概要・用途 |
|------|------------------|------------|
| 要求定義書 | [README.md](../README.md) | 論文、対応データセット、標準評価の入口。 |
| 要件定義書 | [configs/config.py](../configs/config.py)、[configs/config_KITTI.py](../configs/config_KITTI.py) | voxelサイズ、特徴、inlier閾値などの既定値。 |
| WBS / 進捗 | 未管理 | タスク管理資料は現時点でリポジトリに含まれない。必要ならIssueまたはPRで管理する。 |
| テスト資産 | [test.py](../test.py)、[test_KITTI.py](../test_KITTI.py)、[data/](../data/) | 3DMatch/ScanNet/KITTI用の評価・split生成資産。 |
| 既知課題リスト | [RGBD_VGGT_PRIOR.md](RGBD_VGGT_PRIOR.md)、[FCGF #76](https://github.com/chrischoy/FCGF/issues/76)、[FCGF #77](https://github.com/chrischoy/FCGF/issues/77) | FCGF公式URLの障害と代替重み、VGGT prior経路。 |

## 4. タスク境界（任せること / 任せないこと）

### 任せるタスク

- 既存の入力・出力座標系を維持した登録ロジックの修正、テスト、文書化。
- CUDA/PyTorch互換性を確認した依存更新と、再現可能なセットアップ手順の改善。
- 公開可能な小規模テストや、対応数・inlier数・有限値を確認する回帰検証の追加。

### 任せないタスク

- 非公開データ、生成点群、モデル重み、実行ログ、ユーザー固有パスの追加・公開。
- 根拠のないモデル重み差し替え、変換方向・深度単位の破壊的変更。
- 実測評価なしでの精度優位性の断定。

## 5. インタラクション方針

- **回答スタイル:** 結論を先に短く示し、前提・変更・検証結果を箇条書きで続ける。
- **回答手順:** 入出力・座標系を確認してから実装し、GPU依存は小さなsmoke testを通してから
  長時間評価へ進む。
- **禁止事項・注意:** 未確認の性能や互換性を断定しない。データ名、絶対パス、資格情報を
  Issue・コミット・文書へ書かない。
- **秘匿情報の扱い:** ローカル環境変数またはリポジトリ外の設定で渡す。出力は `.gitignore` の
  対象ディレクトリに置く。

## 6. 試行タスク（オンボーディング演習）

1. `python -m py_compile` で `modules/` と `scripts/` の変更対象を構文検査する。
2. `scripts/register_rgbd_sequence_with_vggt_prior.py --help` を実行し、必要な入力と出力が
   すべてCLI引数になっていることを確認する。
3. GPU環境ではFPFH構成で `ViGG` を初期化し、FCGF重みを不要に読み込まないことを確認する。

## 7. 運用ルール・変更管理

- **ドキュメント更新時の記載ルール:** 汎用パスとプレースホルダを用いる。公開済みの一次資料へ
  相対リンクし、個別のデータ名・端末情報は書かない。
- **TBDの扱い:** 未決定事項は `TBD` と根拠を明示し、推測でAPI・座標系・評価閾値を固定しない。
- **レビュー/承認フロー:** 関連テスト、`git diff --check`、依存整合性を確認後、目的が明確な
  小さなコミットとしてレビューに出す。
- **その他の運用ルール:** 実行生成物は追跡しない。CUDA依存の更新時はPython、PyTorch、CUDA、
  PyTorch3D、MinkowskiEngineの組合せを文書化する。

---

### 付録: 参考情報

- **主要リポジトリ/ディレクトリ:** `modules/`（登録本体）、`modules/LightGlue/`、
  `modules/FCGF/`、`configs/`、`datasets/`、`data/`、`scripts/`、`docs/`。
- **代表的なコマンド:** `python test.py`、`python test_KITTI.py`、
  `python scripts/register_rgbd_sequence_with_vggt_prior.py --help`。
- **依存ライブラリ:** PyTorch、Open3D、PyTorch3D、MinkowskiEngine、LightGlue、FCGF、
  OpenCV、Kornia、NumPy。
- **連絡先/責任者:** リポジトリのmaintainerとIssue/PRの担当者を一次窓口とする。個人連絡先は
  この文書に記載しない。

> この文書は必要に応じて拡張・縮退してよいが、変更時も公開可能な情報だけを記載する。
