//! PC の構成の一覧と、測った速さを使い回せるかの判断。

use crate::machine::Gpu;
use densil_core::{Result, pick, tr};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cpu {
    pub name: String,
    /// 物理コアと、論理プロセッサの数。
    pub cores: u32,
    pub threads: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Power {
    Plugged,
    Battery,
    Unknown,
}

impl Power {
    pub fn now() -> Self {
        os::power()
    }
}

/// PC の構成。メモリの空きのように、いつも変わる値は含めない。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hardware {
    /// 使う GPU。
    pub gpu: Option<Gpu>,
    pub cpu: Cpu,
    pub ram_total: u64,
    /// 内蔵 GPU の名前。
    pub igpu: Option<String>,
    pub power: Power,
}

impl Hardware {
    pub fn detect(gpu: Option<&Gpu>, ram_total: u64) -> Result<Self> {
        Ok(Self {
            gpu: gpu.cloned(),
            cpu: Cpu {
                name: cpu_name(),
                cores: os::cores(),
                threads: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
            },
            ram_total,
            igpu: os::igpu()?,
            power: os::power(),
        })
    }

    pub fn fingerprint(&self) -> Fingerprint {
        let g = self.gpu.as_ref();
        Fingerprint {
            version: VERSION,
            gpu: g.map_or(String::new(), |g| g.name.clone()),
            vram_gb: g.map_or(0, |g| gb(g.vram_total)),
            driver: g.map_or(String::new(), |g| g.driver.clone()),
            link: g.and_then(|g| g.link),
            cpu: self.cpu.name.clone(),
            cores: self.cpu.cores,
            ram_gb: gb(self.ram_total),
            igpu: self.igpu.clone().unwrap_or_default(),
        }
    }
}

/// 測り方の版。測る内容か、エンジンの速さを変えたら増やす。
const VERSION: u32 = 1;

/// OS や BIOS の都合による小さな違いは無視する。
fn gb(bytes: u64) -> u32 {
    (bytes as f64 / f64::from(1 << 30)).round() as u32
}

/// 速さを決める構成。1 つでも変わったら、前に測った速さは使えない。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    version: u32,
    gpu: String,
    vram_gb: u32,
    driver: String,
    /// PCIe の世代とレーン数の上限。
    link: Option<(u32, u32)>,
    cpu: String,
    cores: u32,
    ram_gb: u32,
    igpu: String,
}

impl Fingerprint {
    /// `old` のときから変わったもの。空なら、前に測った速さを使える。
    pub fn changes(&self, old: &Self) -> Vec<&'static str> {
        [
            (
                self.version != old.version,
                pick("the way Densil measures", "測り方"),
            ),
            (
                (&self.gpu, self.vram_gb) != (&old.gpu, old.vram_gb),
                pick("the GPU", "GPU"),
            ),
            (
                self.driver != old.driver,
                pick("the GPU driver", "GPU のドライバ"),
            ),
            (self.link != old.link, pick("the PCIe link", "PCIe の接続")),
            (
                (&self.cpu, self.cores) != (&old.cpu, old.cores),
                pick("the CPU", "CPU"),
            ),
            (
                self.ram_gb != old.ram_gb,
                pick("the amount of RAM", "RAM の量"),
            ),
            (
                self.igpu != old.igpu,
                pick("the integrated GPU", "内蔵 GPU"),
            ),
        ]
        .into_iter()
        .filter_map(|(changed, what)| changed.then_some(what))
        .collect()
    }
}

/// `want` に合う GPU の番号。省略すると、VRAM の最も大きいもの。
///
/// `want` は、`doctor` に出る番号か、名前の一部。
pub fn choose_gpu(all: &[Gpu], want: Option<&str>) -> Result<Option<usize>> {
    let Some(want) = want else {
        let size = |&i: &usize| (all[i].vram_total, std::cmp::Reverse(i));
        return Ok((0..all.len()).max_by_key(size));
    };
    let low = want.to_lowercase();
    let named = |g: &Gpu| g.name.to_lowercase().contains(&low);
    let found: Vec<usize> = match want.parse::<usize>() {
        Ok(n) if (1..=all.len()).contains(&n) => vec![n - 1],
        _ => (0..all.len()).filter(|&i| named(&all[i])).collect(),
    };
    if let [one] = found[..] {
        return Ok(Some(one));
    }
    let list: Vec<_> = all
        .iter()
        .enumerate()
        .map(|(i, g)| format!("{}: {}", i + 1, g.name))
        .collect();
    let list = match list.is_empty() {
        true => pick("none", "なし").into(),
        false => list.join(pick(", ", "、")),
    };
    Err(densil_core::Error::invalid(tr!(
        "--gpu {want} does not match exactly one GPU (found {list})",
        "--gpu {want} に合う GPU が 1 つに決まりません(見つかった GPU は {list})"
    )))
}

/// CPUID が返す名前。
fn cpu_name() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
            let regs = (0x8000_0002..=0x8000_0004).map(__cpuid);
            let bytes: Vec<u8> = regs
                .flat_map(|r| [r.eax, r.ebx, r.ecx, r.edx])
                .flat_map(u32::to_le_bytes)
                .take_while(|&b| b != 0)
                .collect();
            let name = String::from_utf8_lossy(&bytes);
            return name.split_whitespace().collect::<Vec<_>>().join(" ");
        }
    }
    String::new()
}

#[cfg(windows)]
mod os {
    use super::*;
    use crate::machine::{Adapter, adapters};
    use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
    };

    /// 計算エンジンが使えるのは Intel の内蔵 GPU だけなので、ほかの会社のものは数えない。
    const INTEL: u32 = 0x8086;

    pub fn cores() -> u32 {
        let mut len = 0;
        // SAFETY: 1 度目は大きさだけを尋ね、2 度目はその大きさの領域を渡す。
        let buf = unsafe {
            let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len);
            let mut buf = vec![0u64; (len as usize).div_ceil(8)];
            let p = buf.as_mut_ptr().cast();
            match GetLogicalProcessorInformationEx(RelationProcessorCore, Some(p), &mut len) {
                Ok(()) => buf,
                Err(_) => return 0,
            }
        };
        // 長さの違う項目が続く。先頭は種類(4 バイト)と、項目の長さ(4 バイト)
        let (mut at, mut n) = (0, 0);
        while at < len as usize {
            let size = (buf[at / 8] >> 32) as usize;
            if size < 8 {
                break;
            }
            (at, n) = (at + size, n + 1);
        }
        n
    }

    pub fn igpu() -> Result<Option<String>> {
        // 専用のメモリが多いものは、単体の GPU
        let inside = |a: &Adapter| a.vendor == INTEL && a.vram_total < 1 << 30;
        Ok(adapters()?.into_iter().find(inside).map(|a| a.name))
    }

    pub fn power() -> Power {
        let mut s = SYSTEM_POWER_STATUS::default();
        // SAFETY: 有効な構造体を渡している。
        match unsafe { GetSystemPowerStatus(&mut s) } {
            Ok(()) if s.ACLineStatus == 0 => Power::Battery,
            Ok(()) if s.ACLineStatus == 1 => Power::Plugged,
            _ => Power::Unknown,
        }
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::*;
    use std::collections::HashSet;
    use std::fs;
    use std::path::PathBuf;

    fn entries(dir: &str) -> impl Iterator<Item = PathBuf> {
        fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| Some(e.ok()?.path()))
    }

    fn read(p: PathBuf) -> Option<String> {
        Some(fs::read_to_string(p).ok()?.trim().to_owned())
    }

    pub fn cores() -> u32 {
        // 同じコアの論理プロセッサは、同じ一覧を持つ
        let list = |p: PathBuf| read(p.join("topology/thread_siblings_list"));
        let all: HashSet<_> = entries("/sys/devices/system/cpu")
            .filter_map(list)
            .collect();
        all.len() as u32
    }

    pub fn igpu() -> Result<Option<String>> {
        let intel = |p: PathBuf| {
            let vendor = read(p.join("device/vendor"))?;
            let device = read(p.join("device/device"))?;
            (vendor == "0x8086").then(|| format!("Intel GPU ({device})"))
        };
        Ok(entries("/sys/class/drm").find_map(intel))
    }

    pub fn power() -> Power {
        let of = |kind: &str| {
            entries("/sys/class/power_supply")
                .filter(|p| read(p.join("type")).as_deref() == Some(kind))
                .collect::<Vec<_>>()
        };
        let mains = of("Mains");
        let on = |p: &PathBuf| read(p.join("online")).as_deref() == Some("1");
        match () {
            _ if mains.iter().any(on) => Power::Plugged,
            _ if !mains.is_empty() => Power::Battery,
            _ if of("Battery").is_empty() => Power::Plugged,
            _ => Power::Unknown,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Machine;

    fn gpu(name: &str, gib: u64) -> Gpu {
        Gpu {
            name: name.into(),
            uuid: String::new(),
            driver: "600.1".into(),
            link: Some((4, 8)),
            vram_total: gib << 30,
            vram_available: gib << 29,
        }
    }

    pub(crate) fn pc() -> Hardware {
        Hardware {
            gpu: Some(gpu("GPU A", 8)),
            cpu: Cpu {
                name: "CPU A".into(),
                cores: 8,
                threads: 16,
            },
            ram_total: 32 << 30,
            igpu: Some("iGPU A".into()),
            power: Power::Plugged,
        }
    }

    /// 速さが変わる項目を 1 つ変えると、その項目だけを理由に測り直す。変わらない項目では測り直さない。
    #[test]
    fn one_change_decides_whether_to_measure_again() {
        type Change = fn(&mut Hardware);
        fn g(h: &mut Hardware) -> &mut Gpu {
            h.gpu.as_mut().unwrap()
        }
        let again: [(Change, &str); 10] = [
            (|h| h.gpu = Some(gpu("GPU B", 8)), "the GPU"),
            (|h| g(h).vram_total = 12 << 30, "the GPU"),
            (|h| g(h).driver = "601.0".into(), "the GPU driver"),
            (|h| g(h).link = Some((4, 4)), "the PCIe link"),
            (|h| g(h).link = Some((3, 8)), "the PCIe link"),
            (|h| h.cpu.name = "CPU B".into(), "the CPU"),
            (|h| h.cpu.cores = 6, "the CPU"),
            (|h| h.ram_total = 64 << 30, "the amount of RAM"),
            (|h| h.igpu = None, "the integrated GPU"),
            (|h| h.igpu = Some("iGPU B".into()), "the integrated GPU"),
        ];
        let old = pc().fingerprint();
        for (change, why) in again {
            let mut h = pc();
            change(&mut h);
            assert_eq!(h.fingerprint().changes(&old), [why]);
        }
        let same: [Change; 5] = [
            |_| {},
            |h| g(h).vram_available = 1,
            |h| h.power = Power::Battery,
            // 起動のたびに少し変わる量
            |h| h.ram_total -= 100 << 20,
            |h| g(h).uuid = "GPU-1".into(),
        ];
        for change in same {
            let mut h = pc();
            change(&mut h);
            assert!(h.fingerprint().changes(&old).is_empty());
        }
        let newer = Fingerprint {
            version: VERSION + 1,
            ..old.clone()
        };
        assert_eq!(newer.changes(&old), ["the way Densil measures"]);
    }

    #[test]
    fn a_gpu_is_chosen_by_number_name_or_size() {
        let all = [gpu("RTX 3060", 12), gpu("RTX 4090", 24), gpu("RTX 4060", 8)];
        let get = |w: Option<&str>| choose_gpu(&all, w).unwrap();
        assert_eq!(get(None), Some(1));
        assert_eq!(get(Some("3")), Some(2));
        assert_eq!(get(Some("rtx 3060")), Some(0));
        // 番号の範囲になければ、名前の一部とみなす
        assert_eq!(get(Some("4060")), Some(2));
        for bad in ["RTX", "0", "Arc", "60"] {
            assert!(choose_gpu(&all, Some(bad)).is_err(), "{bad}");
        }
        let twins = [gpu("X", 8), gpu("X", 8)];
        assert_eq!(choose_gpu(&twins, None).unwrap(), Some(0));
        assert_eq!(choose_gpu(&[], None).unwrap(), None);
    }

    #[test]
    fn detects_the_parts_of_this_pc() {
        let m = Machine::detect(None).unwrap();
        let h = Hardware::detect(m.gpu.as_ref(), m.ram_total).unwrap();
        assert!(h.cpu.cores > 0 && h.cpu.cores <= h.cpu.threads, "{h:?}");
        assert!(!h.cpu.name.is_empty());
        println!("{h:?}");
    }
}
