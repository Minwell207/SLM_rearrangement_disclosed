# SLM_Rearrangement
SLM を用いた並列rearrangementソフトウェアのリポジトリです。

### 主な機能
- **Path matching アルゴリズム**: 初期ロード位置からターゲット位置までの移動パスを計算
- **GPU による高速ホログラム計算**: GPU FFT を使って tweezer intensity map からホログラムを高速に計算

## インストール
### Expected Environment
- Windows 11 Pro
- Python >=3.10 (64bit)

### セットアップ
<u>テスト環境</u>
仮想環境の利用を推奨します。

今回は[uv](https://github.com/astral-sh/uv)を使用する。
```bash
# 仮想環境の構築
uv venv --python <pythonバージョン>

# 仮想環境のアクティベーション
source .venv/bin/activate   # macOS / Linux
#または
.venv\Scripts\activate #Windows

# 依存関係のインストール
uv sync
```



## GPU計算のための依存関係
GPU 計算では、NumPy / SciPy のバージョンが GPU モジュール（CuPy など）と合っていないと動作しないことがあります。
本リポジトリでは依存関係をロックしているので、以下のコマンドでGPUモジュールをインストール可能です。

```bash
uv sync
```
念のため、要点だけ明示します。

- CUDA Toolkit: v11.8（推奨）
   - インストール: https://developer.nvidia.com/cuda-11-8-0-download-archive?target_os=Windows
   - 例: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8` にパスを通す
- CuPy: CUDA Toolkit（例: 11.8）と整合するビルドを使用
   ```bash
   uv add cupy-cuda11x
   ```
- NumPy: v1.22〜v2.3 をサポート
- SciPy（オプション）: v1.7〜v1.14 をサポート

(GeForce RTX 5090の場合)
この場合はCUDA Toolkit v11.8が使用できない。
- CUDA Toolkit: v13.2（推奨v13以上が安定）
   - インストール: https://developer.nvidia.com/cuda-13-2-0-download-archive
   - 例: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2` にパスを通す
- CuPy: CUDA Toolkit（例: 13.2）と整合するビルドを使用
   ```bash
   uv add cupy-cuda13x==14.0.1
   ```
- NumPy: >=v2.0, <=v2.3 をサポート
- SciPy（オプション）: v1.1〜v1.14 をサポート



#### 注意点
1. **セットアップの推奨**:
   CuPy をインストールする前に、`setuptools` と `pip` を最新バージョンにアップグレードしてください。
   ```bash
   uv add setuptools pip
   ```

2. **追加ライブラリのインストール**:
   CuPy の追加機能を有効にするには、以下のコマンドでライブラリをインストールできます。
   ```bash
   uv run python -m cupyx.tools.install_library --cuda 11.x --library cutensor
   ```

3. **Python のバージョン**:
   Python 3.10 から 3.13 がサポート。

4. Cupyを使用する場合は、リポジトリのパスに日本語が含まれているとcompile errorが発生することがあるため、パスがすべて英語のディレクトリ下で環境を構築する必要があります。

## プロジェクト構造
```
SLM_rearrangement/
├── nbs/                          # Jupyter Notebook files
│   ├── data/
│   ├── gif/
│   ├── cupy_map_pos_to_grid.ipynb
│   ├── distance.ipynb
│   ├── field_linear_interpolation_test.ipynb
│   ├── interpolate_time.ipynb
│   ├── path_matching.ipynb
│
├── src/
│   ├── hologram_calculator/
│   │   ├── cpu_module.py
│   │   ├── cupy_module.py
│   │   ├── cupy_tools.py
│   │   ├── FFT.py
│   │   ├── hologram_generator.py
│   │   └── __init__.py
│   └── path_matching/
│       ├── path_matching.py
│       └── __init__.py
│
├── bandit.yaml                   # セキュリティチェック設定
├── pyproject.toml                # プロジェクト設定
├── README.md                     # このファイル
└── .pre-commit-config.yaml       # pre-commit設定
```

#### メモ: `int.bit_count()` について
本プロジェクト（特に path matching 周り）では `int.bit_count()` を使用しています。
`int.bit_count()` は **Python 3.10 以上**で利用可能なため、Python 3.9 などでは `AttributeError` になります。

- Python 3.10+ を使うのが推奨です。
- もし 3.9 互換にしたい場合は、popcount を `bin(x).count("1")` などに置き換える必要がありますが、けた違いに遅いです。


## Contact
- Shuntaro Kanai
- Toshi Kusano

## 参考文献
 - **Path matching algorithm** : [AI-Enabled Parallel Assembly of Thousands of Defect-Free Neutral Atom Arrays](https://doi.org/10.1103/2ym8-vs82)
 - Schreck Group's rearrangement program : [Git Repository](https://github.com/StrontiumGroup/SLMSorting)
 - **Low flicker transport** : [Parallel assembly of neutral atom arrays with an SLM using linear phase interpolation](https://arxiv.org/abs/2501.01391)
