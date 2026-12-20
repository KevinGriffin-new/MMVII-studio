# Building & Packaging MMVII Studio on Intel macOS 11+ (Big Sur `x86_64`)

This guide captures the verified end-to-end build and self-contained `.dmg` packaging
workflow tested on an **Early-2015 13" Retina MacBook Pro (`MacBookPro12,1`, Intel `x86_64`,
macOS 11.7.11 Big Sur / Darwin 20.6.0, Apple Clang 13.0.0)** — with **72/72 MMVII C++
benchmarks** and **233/233 MMVII Studio tests** passing natively without upgrading to
Monterey.

> **Why ship a self-contained `.dmg`?**
> Homebrew no longer ships prebuilt bottles for macOS 11–13, and building GDAL + PROJ +
> MMVII from source on an older Intel Mac requires careful dependency wrangling. A
> single signed, notarized `.dmg` built with `scripts/build_macos_bundle.sh` bundles
> Python 3.12, PySide6/PyVista/pyproj (`proj.db`), **MMVII + relocated `.dylib`s**, and
> **RTKLIB (`rnx2rtkp` + `convbin`)** inside `MMVII Studio.app` — requiring **zero**
> Homebrew, MacPorts, Xcode, or terminal setup for end users on macOS 11–15 Intel Macs.

---

## 1. Python 3.12 + MMVII Studio (prebuilt wheels only)

Install prebuilt Python 3.12 via MacPorts (avoiding Homebrew's from-source Python build on
Big Sur), create a virtualenv, and install with `packaging/macos/constraints-macos11.txt`:

```zsh
sudo port install python312
cd ~/code/MMVII-studio
/opt/local/bin/python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --prefer-binary -c packaging/macos/constraints-macos11.txt -e ".[test]"
.venv/bin/mmvii-studio --doctor
```

Why the constraints file is needed on macOS 11 `x86_64`:
- `PySide6-Essentials>=6.5,<6.8` — Qt 6.7.3 is the last Qt 6 release targeting macOS 11 (6.8+ requires macOS 12+).
- `vtk<9.4` — retains prebuilt `macosx_11_0_x86_64` wheels.
- `pyproj>=3.6,<3.8` — retains prebuilt `macosx_11_0_x86_64` wheels with bundled `proj.db`.

---

## 2. Native MMVII C++ Build Dependencies (fast path — avoids `libgcc15`)

Installing `port install gdal` on Big Sur pulls in `postgresql18` and bootstraps `libgcc15`
from source (2–4 hours). Instead, install only the pure-C/C++ MacPorts packages and build a
lean **GDAL 3.9.3** with Apple Clang (~3 minutes):

```zsh
sudo port install proj9 xercesc3 pkgconfig libomp ninja ccache
```

Build lean GDAL 3.9.3 into `/usr/local/opt/gdal-min` with internal JPEG, PNG, BMP, and GIF
drivers enabled (required by MMVII's `cGdalApi` and `Bench 1`) and `-DCMAKE_IGNORE_PREFIX_PATH=/usr/local`
so it never links stray Homebrew libraries:

```zsh
curl -L https://github.com/OSGeo/gdal/releases/download/v3.9.3/gdal-3.9.3.tar.gz -o /tmp/gdal-3.9.3.tar.gz
tar -xzf /tmp/gdal-3.9.3.tar.gz -C /tmp
cmake -S /tmp/gdal-3.9.3 -B /tmp/gdal-3.9.3/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local/opt/gdal-min \
  -DCMAKE_PREFIX_PATH="/opt/local;/opt/local/lib/proj9" \
  -DCMAKE_IGNORE_PREFIX_PATH=/usr/local \
  -DGDAL_BUILD_OPTIONAL_DRIVERS=OFF \
  -DOGR_BUILD_OPTIONAL_DRIVERS=OFF \
  -DGDAL_ENABLE_DRIVER_JPEG=ON \
  -DGDAL_ENABLE_DRIVER_PNG=ON \
  -DGDAL_ENABLE_DRIVER_BMP=ON \
  -DGDAL_ENABLE_DRIVER_GIF=ON \
  -DGDAL_USE_JPEG_INTERNAL=ON \
  -DGDAL_USE_PNG_INTERNAL=ON \
  -DGDAL_USE_GIF_INTERNAL=ON \
  -DGDAL_USE_ZSTD=OFF \
  -DBUILD_APPS=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF \
  -DBUILD_TESTING=OFF
cmake --build /tmp/gdal-3.9.3/build -j$(sysctl -n hw.ncpu)
sudo cmake --install /tmp/gdal-3.9.3/build
```

---

## 3. Building MMVII C++ with Apple Clang 13 + `libc++`

Two small compatibility fixes are needed on upstream MMVII with Apple Clang 13 (`-Werror`)
and Big Sur's `libc++`:

1. **`src/Sensors/Measures.cpp`** (`-Werror,-Wmissing-braces` on `cArray`, which inherits from `std::array`):
   - Line 610: `mSigma2   {{aS2,0,aS2}},`
   - Line 813: `mOptSigma2.emplace(); mOptSigma2->fill(0.f);`
2. **`src/Serial/ElemStrToVal.cpp`** (`libc++` `std::vector<bool>` const-iterator proxy reference in `Vect2Str<bool>`):
   Add right after `cStrIO<bool>::ToStr`:
   ```cpp
   #ifdef _LIBCPP_VERSION
   using tVecBoolConstRef = std::decay_t<decltype(*std::declval<const std::vector<bool>&>().begin())>;
   template <>  std::string cStrIO<tVecBoolConstRef>::ToStr(const tVecBoolConstRef & anI)
   {
       return cStrIO<bool>::ToStr(static_cast<bool>(anI));
   }
   #endif
   ```

Configure, run the two-pass `full` build (`GenCodeSymDer`), and verify all 72 self-tests:

```zsh
cd ~/code/MMVII
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH="/opt/local;/opt/local/lib/proj9;/usr/local/opt/gdal-min" \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/local/include/libomp" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY=/opt/local/lib/libomp/libomp.dylib \
  -DvMMVII_BUILD=OFF
CMAKE_BUILD_PARALLEL_LEVEL=$(sysctl -n hw.ncpu) cmake --build build --target full
./bin/MMVII Bench 1
```

---

## 4. Building RTKLIB-EX (`rnx2rtkp` + `convbin`)

```zsh
curl -L https://github.com/rtklibexplorer/RTKLIB/archive/refs/tags/v2.5.1.tar.gz -o /tmp/rtklib-2.5.1.tar.gz
tar -xzf /tmp/rtklib-2.5.1.tar.gz -C /tmp
make -C /tmp/RTKLIB-2.5.1/app/consapp/rnx2rtkp/gcc CC=clang \
  OPTS="-DTRACE -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE" LDLIBS="-lm"
make -C /tmp/RTKLIB-2.5.1/app/consapp/convbin/gcc CC=clang \
  OPTIONS="-DTRACE -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 -D_DARWIN_C_SOURCE" LDLIBS="-lm"
sudo install -m 755 \
  /tmp/RTKLIB-2.5.1/app/consapp/rnx2rtkp/gcc/rnx2rtkp \
  /tmp/RTKLIB-2.5.1/app/consapp/convbin/gcc/convbin \
  /usr/local/bin/
```

Both binaries link only Apple's `/usr/lib/libSystem.B.dylib`.

---

## 5. Building a Self-Contained, Relocatable `.dmg`

`scripts/build_macos_bundle.sh` stages `MMVII` (with `MMVII-RessourceDir/`,
`MMVII-LocalParameters/`, and all non-system `.dylib`s recursively relocated to
`@loader_path/../lib/` via `otool -L` + `install_name_tool`), stages `rnx2rtkp` + `convbin`,
verifies zero external `/opt/local` / `/opt/homebrew` / `/usr/local` dylib references remain,
builds `MMVII Studio.app` via Briefcase, and signs + notarizes the `.dmg`:

```zsh
cd ~/code/MMVII-studio
chmod +x scripts/build_macos_bundle.sh
DEVELOPER_ID="Developer ID Application: KEVIN KING GRIFFIN (U57D9AH736)" \
  scripts/build_macos_bundle.sh \
  --version 0.1.7 \
  --mmvii ~/code/MMVII \
  --rtklib /usr/local/bin/rnx2rtkp
```

(Omit `DEVELOPER_ID=...` for a quick local ad-hoc-signed `.dmg` test, or pass
`APPLE_ID` + `APPLE_APP_PASSWORD` + `APPLE_TEAM_ID` to notarize and staple automatically.)

### Publishing alongside Apple Silicon in Homebrew Cask

Upload the Intel `.dmg` to the matching GitHub Release and regenerate `Casks/mmvii-studio.rb`
with both architectures (`arch arm: "arm64", intel: "x86_64"`):

```zsh
gh release upload v0.1.7 dist/homebrew/MMVII-Studio-0.1.7-macos-x86_64.dmg --repo KevinGriffin-new/MMVII-studio
python scripts/build_homebrew_formula.py \
  --version 0.1.7 \
  --dmg-sha256 "<arm64_dmg_sha256>" \
  --dmg-x86-64-file dist/homebrew/MMVII-Studio-0.1.7-macos-x86_64.dmg \
  --cask-out Casks/mmvii-studio.rb
```

Then both Apple Silicon and Intel Mac users install the exact matching native `.dmg` via:

```zsh
brew tap KevinGriffin-new/mmvii-studio https://github.com/KevinGriffin-new/MMVII-studio
brew install --cask mmvii-studio
```

And users without Homebrew (including macOS 11 Big Sur) simply download
`MMVII-Studio-<version>-macos-x86_64.dmg` from GitHub Releases and drag `MMVII Studio.app`
into `/Applications`.
