Name:           speakerdesk
Version:        0.8.3
Release:        7%{?dist}
Summary:        Record meetings, transcribe audio and dictate notes locally
License:        MIT AND Apache-2.0 AND BSD-3-Clause AND OFL-1.1 AND MPL-2.0
URL:            https://github.com/TheGreenCedar/Speakerdesk
Source0:        %{name}-%{version}.tar.zst
ExclusiveArch:  x86_64

BuildRequires:  cargo >= 1.99
BuildRequires:  rust >= 1.99
BuildRequires:  git-core tar zstd
BuildRequires:  gcc-c++ cmake ninja-build make python3 >= 3.13
BuildRequires:  pkgconf-pkg-config gtk3-devel webkit2gtk4.1-devel
BuildRequires:  pulseaudio-libs-devel pipewire-devel json-glib-devel at-spi2-core-devel
BuildRequires:  libappindicator-gtk3-devel libxdo-devel openssl-devel
BuildRequires:  desktop-file-utils appstream
Requires:       libappindicator-gtk3%{?_isa}
Requires:       gstreamer1-plugins-base%{?_isa} gstreamer1-plugins-good%{?_isa}
Requires:       xdg-desktop-portal
Recommends:     pipewire-pulseaudio

# The capture receipt and the ONNX loader verify exact bytes at runtime.
# Don't let post-processing change either binary or expose private SONAMEs.
%global debug_package %{nil}
%global __os_install_post %{nil}
%global __provides_exclude_from ^%{_libexecdir}/speakerdesk/.*$
%global appid com.speakerdesk.Speakerdesk

%description
Transcribe microphone and desktop audio locally. Review speaker-labelled
passages, play back recordings, dictate notes and export text or subtitles.
Transcription models are downloaded separately at the user's request.

%prep
%autosetup -p1

%build
export CARGO_HOME="$PWD/.cargo-home" CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS=%{_smp_build_ncpus}
export CARGO_PROFILE_RELEASE_STRIP=symbols
# The upstream CMake builder keeps the required per-file flags for
# jitterentropy even when RPM injects optimization flags into CFLAGS.
export AWS_LC_SYS_CMAKE_BUILDER=1
bash scripts/build_linux.sh

%install
install -d %{buildroot}%{_libexecdir} %{buildroot}%{_bindir}
bash scripts/stage_linux.sh %{buildroot}%{_libexecdir}/speakerdesk
ln -s ../libexec/speakerdesk/launch %{buildroot}%{_bindir}/speakerdesk
install -Dm644 packaging/linux/%{appid}.desktop %{buildroot}%{_datadir}/applications/%{appid}.desktop
install -Dm644 packaging/linux/%{appid}.metainfo.xml %{buildroot}%{_datadir}/metainfo/%{appid}.metainfo.xml
install -Dm644 desktop/src-tauri/icons/icon.png %{buildroot}%{_datadir}/icons/hicolor/512x512/apps/%{appid}.png

%check
desktop-file-validate %{buildroot}%{_datadir}/applications/%{appid}.desktop
appstreamcli validate --no-net --strict %{buildroot}%{_datadir}/metainfo/%{appid}.metainfo.xml
app=%{buildroot}%{_libexecdir}/speakerdesk
test "$(readlink -f %{buildroot}%{_bindir}/speakerdesk)" = "$app/launch"
bash scripts/fetch_linux_runtime.sh "$app/runtime"
python3 - "$app" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
receipt = json.loads((root / 'speakerdesk-capture.capability.json').read_text())
assert hashlib.sha256((root / 'speakerdesk-capture').read_bytes()).hexdigest() == receipt['helper_sha256']
PY

%files
%license LICENSE
%{_bindir}/speakerdesk
%{_libexecdir}/speakerdesk/
%{_datadir}/applications/%{appid}.desktop
%{_datadir}/metainfo/%{appid}.metainfo.xml
%{_datadir}/icons/hicolor/512x512/apps/%{appid}.png
