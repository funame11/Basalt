//! 使える VRAM と RAM の検出。

use crate::hardware::{Hardware, choose_gpu};
use densil_core::{Error, Result, tr};
use nvml_wrapper::Nvml;
use serde::Serialize;
use std::path::Path;
use std::sync::OnceLock;

const MIB: u64 = 1 << 20;

/// 検出した生の値。テストでは任意の値を入れて使う。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Machine {
    pub gpu: Option<Gpu>,
    pub ram_total: u64,
    pub ram_available: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Gpu {
    pub name: String,
    /// CUDA で 1 つを指定するための番号。分からなければ空。
    pub uuid: String,
    pub driver: String,
    /// PCIe の世代とレーン数の上限。
    pub link: Option<(u32, u32)>,
    pub vram_total: u64,
    /// このプロセスが今から確保できる量。Windows では OS が許す予算から使用中の量を引いた値。
    pub vram_available: u64,
}

impl Gpu {
    /// 同じ GPU か。
    pub fn is(&self, o: &Self) -> bool {
        (&self.name, &self.uuid) == (&o.name, &o.uuid)
    }
}

impl Machine {
    /// いまの PC の構成。
    pub fn hardware(&self) -> Result<Hardware> {
        Hardware::detect(self.gpu.as_ref(), self.ram_total)
    }
}

/// 使わずに残す量。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reserve {
    /// CUDA 自身が使う分(約 100 MiB)と、ほかのアプリの変動に備える分。超えると RAM へ退避して急に遅くなる。
    ///
    /// 計画は予算をほぼ使い切る。起動した直後に、空きが足りないと判断しない量(64 MiB)が残るようにする。
    pub vram: u64,
    pub ram: u64,
}

impl Default for Reserve {
    fn default() -> Self {
        Self {
            vram: 192 * MIB,
            ram: 2048 * MIB,
        }
    }
}

/// 計画に使える量。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Budget {
    pub vram: u64,
    pub ram: u64,
}

impl Machine {
    /// `gpu` は、使う GPU の番号か名前。省略すると、VRAM の最も大きいもの。
    pub fn detect(gpu: Option<&str>) -> Result<Self> {
        let (ram_total, ram_available) = os::ram()?;
        let mut all = gpus()?;
        let at = choose_gpu(&all, gpu)?;
        Ok(Self {
            gpu: at.map(|i| all.swap_remove(i)),
            ram_total,
            ram_available,
        })
    }

    /// 余裕枠を引き、利用者が決めた上限(あれば)で抑える。
    pub fn budget(&self, r: Reserve, vram_limit: Option<u64>, ram_limit: Option<u64>) -> Budget {
        let vram = self.gpu.as_ref().map_or(0, |g| g.vram_available);
        let cap = |v: u64, limit: Option<u64>| limit.map_or(v, |l| v.min(l));
        Budget {
            vram: cap(vram.saturating_sub(r.vram), vram_limit),
            ram: cap(self.ram_available.saturating_sub(r.ram), ram_limit),
        }
    }
}

/// この PC にある NVIDIA の GPU。
pub fn gpus() -> Result<Vec<Gpu>> {
    os::gpus()
}

/// NVML が教える、変わらない情報。
#[cfg_attr(not(windows), allow(dead_code))]
struct Details {
    /// デバイスとサブシステムの番号。
    ids: (u32, u32),
    uuid: String,
    driver: String,
    link: Option<(u32, u32)>,
}

impl Details {
    fn of(n: &Nvml, d: &nvml_wrapper::Device) -> Self {
        let ids = d.pci_info().ok();
        let link = d.max_pcie_link_gen().ok().zip(d.max_pcie_link_width().ok());
        Self {
            ids: ids.map_or((0, 0), |p| {
                (p.pci_device_id, p.pci_sub_system_id.unwrap_or(0))
            }),
            uuid: d.uuid().unwrap_or_default(),
            driver: n.sys_driver_version().unwrap_or_default(),
            link,
        }
    }
}

/// ドライバを調べる窓口。ドライバがない PC では `None`。
fn nvml() -> Option<&'static Nvml> {
    static ONE: OnceLock<Option<Nvml>> = OnceLock::new();
    ONE.get_or_init(|| Nvml::init().ok()).as_ref()
}

/// フォルダのあるドライブで、利用者が使える空き。
pub fn free_space(dir: &Path) -> Result<u64> {
    os::free_space(dir)
}

#[cfg(windows)]
mod os {
    use super::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows::core::{HSTRING, Interface};

    const NVIDIA: u32 = 0x10DE;

    /// 画面に出力できる装置。
    pub struct Adapter {
        pub vendor: u32,
        pub name: String,
        /// デバイスとサブシステムの番号。
        ids: (u32, u32),
        pub vram_total: u64,
        vram_available: u64,
    }

    pub fn ram() -> Result<(u64, u64)> {
        let mut m = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: 大きさを設定した有効な構造体を渡している。
        unsafe { GlobalMemoryStatusEx(&mut m) }.map_err(|e| {
            Error::Engine(tr!(
                "cannot read the amount of RAM: {e}",
                "RAM の量を取得できません: {e}"
            ))
        })?;
        Ok((m.ullTotalPhys, m.ullAvailPhys))
    }

    pub fn free_space(dir: &Path) -> Result<u64> {
        let mut free = 0;
        // SAFETY: 終端のある文字列と、有効な変数を渡している。
        unsafe { GetDiskFreeSpaceExW(&HSTRING::from(dir), Some(&mut free), None, None) }
            .map_err(|e| Error::io(dir.display(), e.into()))?;
        Ok(free)
    }

    pub fn adapters() -> Result<Vec<Adapter>> {
        let err = |e| {
            Error::Engine(tr!(
                "cannot check the GPU through DXGI: {e}",
                "DXGI で GPU を調べられません: {e}"
            ))
        };
        let mut v = Vec::new();
        // SAFETY: COM の戻り値は windows クレートが検査し、解放も行う。
        unsafe {
            let f: IDXGIFactory1 = CreateDXGIFactory1().map_err(err)?;
            for i in 0.. {
                let Ok(a) = f.EnumAdapters1(i) else { break };
                let d = a.GetDesc1().map_err(err)?;
                let a: IDXGIAdapter3 = a.cast().map_err(err)?;
                let mut m = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut m)
                    .map_err(err)?;
                let end = d.Description.iter().position(|&c| c == 0).unwrap_or(128);
                v.push(Adapter {
                    vendor: d.VendorId,
                    name: String::from_utf16_lossy(&d.Description[..end]),
                    ids: (d.DeviceId << 16 | d.VendorId, d.SubSysId),
                    vram_total: d.DedicatedVideoMemory as u64,
                    vram_available: m.Budget.saturating_sub(m.CurrentUsage),
                });
            }
        }
        Ok(v)
    }

    pub fn gpus() -> Result<Vec<Gpu>> {
        static KNOWN: OnceLock<Vec<Details>> = OnceLock::new();
        let known = KNOWN.get_or_init(|| {
            let Some(n) = nvml() else { return Vec::new() };
            let all = (0..n.device_count().unwrap_or(0)).filter_map(|i| n.device_by_index(i).ok());
            all.map(|d| Details::of(n, &d)).collect()
        });
        // 同じ製品が 2 つあれば、出てきた順に対応させる
        let mut left: Vec<&Details> = known.iter().collect();
        let all = adapters()?.into_iter().filter(|a| a.vendor == NVIDIA);
        Ok(all
            .map(|a| {
                let at = left.iter().position(|d| d.ids == a.ids);
                let d = at.map(|i| left.remove(i));
                Gpu {
                    name: a.name,
                    uuid: d.map_or(String::new(), |d| d.uuid.clone()),
                    driver: d.map_or(String::new(), |d| d.driver.clone()),
                    link: d.and_then(|d| d.link),
                    vram_total: a.vram_total,
                    vram_available: a.vram_available,
                }
            })
            .collect())
    }
}

#[cfg(windows)]
pub(crate) use os::{Adapter, adapters};

#[cfg(target_os = "linux")]
mod os {
    use super::*;
    use densil_core::pick;

    pub fn ram() -> Result<(u64, u64)> {
        let s =
            std::fs::read_to_string("/proc/meminfo").map_err(|e| Error::io("/proc/meminfo", e))?;
        super::meminfo(&s).ok_or_else(|| {
            Error::format(pick(
                "cannot read /proc/meminfo",
                "/proc/meminfo を読めません",
            ))
        })
    }

    pub fn free_space(dir: &Path) -> Result<u64> {
        let out = std::process::Command::new("df")
            .args(["-PB1", "--"])
            .arg(dir)
            .output()
            .map_err(|e| Error::io("df", e))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let free = text
            .lines()
            .nth(1)
            .and_then(|l| l.split_whitespace().nth(3));
        free.and_then(|s| s.parse().ok()).ok_or_else(|| {
            Error::format(pick(
                "cannot read the output of df",
                "df の結果を読めません",
            ))
        })
    }

    pub fn gpus() -> Result<Vec<Gpu>> {
        // ドライバがない PC は「GPU なし」として扱う
        let Some(n) = nvml() else {
            return Ok(Vec::new());
        };
        let err = |e| {
            Error::Engine(tr!(
                "cannot check the GPU through NVML: {e}",
                "NVML で GPU を調べられません: {e}"
            ))
        };
        (0..n.device_count().map_err(err)?)
            .map(|i| {
                let d = n.device_by_index(i).map_err(err)?;
                let m = d.memory_info().map_err(err)?;
                let more = Details::of(n, &d);
                Ok(Gpu {
                    name: d.name().map_err(err)?,
                    uuid: more.uuid,
                    driver: more.driver,
                    link: more.link,
                    vram_total: m.total,
                    vram_available: m.free,
                })
            })
            .collect()
    }
}

/// `/proc/meminfo` から (全体, 利用可能) をバイトで得る。
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn meminfo(s: &str) -> Option<(u64, u64)> {
    let get = |k: &str| {
        let v = s.lines().find_map(|l| l.strip_prefix(k))?;
        let kib: u64 = v.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    };
    Some((get("MemTotal:")?, get("MemAvailable:")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_this_machine() {
        let m = Machine::detect(None).unwrap();
        assert!(m.ram_available > 0 && m.ram_available <= m.ram_total);
        if let Some(g) = &m.gpu {
            assert!(
                !g.name.is_empty() && g.vram_available <= g.vram_total,
                "{g:?}"
            );
        }
        println!("{m:?}");
    }

    #[test]
    fn finds_the_free_space() {
        assert!(free_space(&std::env::temp_dir()).unwrap() > 0);
        assert!(free_space(Path::new("no/such/folder")).is_err());
    }

    #[test]
    fn budget_keeps_the_reserve_and_the_limit() {
        let m = Machine {
            gpu: Some(Gpu {
                name: "x".into(),
                uuid: String::new(),
                driver: String::new(),
                link: None,
                vram_total: 8000 * MIB,
                vram_available: 7000 * MIB,
            }),
            ram_total: 32000 * MIB,
            ram_available: 1000 * MIB,
        };
        let r = Reserve::default();
        let b = m.budget(r, None, None);
        assert_eq!((b.vram, b.ram), (6808 * MIB, 0));
        assert_eq!(m.budget(r, Some(MIB), None).vram, MIB);
        assert_eq!(m.budget(r, Some(u64::MAX), None).vram, 6808 * MIB);
        let none = Machine { gpu: None, ..m };
        assert_eq!(none.budget(r, None, None).vram, 0);
    }

    #[test]
    fn reads_meminfo() {
        let s = "MemTotal:       32000 kB\nMemFree: 1 kB\nMemAvailable:   20000 kB\n";
        assert_eq!(meminfo(s), Some((32000 << 10, 20000 << 10)));
        assert_eq!(meminfo("MemTotal: x kB\n"), None);
    }
}
