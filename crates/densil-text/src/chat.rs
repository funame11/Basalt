//! チャットテンプレート(Hugging Face の Jinja)の展開。

use densil_core::{Error, Result, tr};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind};
use serde_json::{Map, Value};

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// `enable_thinking` で推論を省けるか。
    thinking: bool,
    /// 呼び出しの番号を、英数字 9 文字に限るか(Mistral)。
    short_ids: bool,
    /// テンプレートが `developer` の役割を知っているか。
    developer: bool,
    /// 推論の強さの最大が `high` ではなく `xhigh` か。
    xhigh: bool,
}

/// 展開に使える手数。長い会話でも足りる一方、終わらないテンプレートは 1 秒ほどで止まる。
const FUEL: u64 = 50_000_000;

/// 番号を、同じものは同じになるように、英数字 9 文字へ直す。
fn short_id(id: &str) -> String {
    if id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return id.to_owned();
    }
    let mut h = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut next = || {
        let c = b"0123456789abcdefghijklmnopqrstuvwxyz"[(h % 36) as usize];
        h /= 36;
        char::from(c)
    };
    (0..9).map(|_| next()).collect()
}

fn shorten_ids(messages: &mut Value) {
    let short = |v: Option<&mut Value>| {
        if let Some(v) = v
            && let Some(s) = v.as_str().map(short_id)
        {
            *v = s.into();
        }
    };
    for m in messages.as_array_mut().into_iter().flatten() {
        short(m.get_mut("tool_call_id"));
        let calls = m.get_mut("tool_calls").and_then(Value::as_array_mut);
        calls
            .into_iter()
            .flatten()
            .for_each(|c| short(c.get_mut("id")));
    }
}

/// Python の `json.dumps(ensure_ascii=False)` と同じ区切りで書く。
fn python_json(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            for (i, v) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_json(v, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, v)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::from(k.as_str()).to_string());
                out.push_str(": ");
                python_json(v, out);
            }
            out.push('}');
        }
        v => out.push_str(&v.to_string()),
    }
}

fn tojson(v: minijinja::Value, _: Kwargs) -> Result<minijinja::Value, minijinja::Error> {
    let v = serde_json::to_value(&v)
        .map_err(|e| minijinja::Error::new(ErrorKind::BadSerialization, e.to_string()))?;
    let mut s = String::new();
    python_json(&v, &mut s);
    Ok(minijinja::Value::from_safe_string(s))
}

/// OpenAI 形式では文字列で届く `arguments` を、テンプレートが求める値に直す。
fn parse_arguments(messages: &mut Value) {
    let calls = messages
        .as_array_mut()
        .into_iter()
        .flatten()
        .filter_map(|m| m.get_mut("tool_calls")?.as_array_mut())
        .flatten();
    for c in calls {
        if let Some(a) = c.pointer_mut("/function/arguments")
            && let Some(parsed) = a.as_str().and_then(|s| serde_json::from_str(s).ok())
        {
            *a = parsed;
        }
    }
}

/// `{% generation %}` は学習時に範囲を示すための HF の拡張で、展開結果には影響しない。
/// 前後の空白の扱いを保つため、同じ書き方の `if true` に置き換える。
fn drop_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut parts = source.split("{%");
    out.push_str(parts.next().unwrap_or(""));
    for p in parts {
        out.push_str("{%");
        let body = p.trim_start_matches(['-', '+']);
        let name = body.trim_start();
        let lead = &p[..p.len() - name.len()];
        let (tag, with) = if name.starts_with("generation") {
            ("generation", "if true")
        } else if name.starts_with("endgeneration") {
            ("endgeneration", "endif")
        } else {
            out.push_str(p);
            continue;
        };
        out.push_str(lead);
        out.push_str(with);
        out.push_str(&name[tag.len()..]);
    }
    out
}

impl ChatTemplate {
    pub fn new(source: &str, bos: String, eos: String) -> Result<Self> {
        let mut env = Environment::new();
        env.set_fuel(Some(FUEL));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| Error::invalid(e.to_string()))?,
        );
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |m: String| -> Result<(), _> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, m))
        });
        env.add_function("strftime_now", |f: String| strftime(&f, now()));
        env.add_template_owned("chat", drop_generation_tags(source))
            .map_err(|e| {
                Error::unsupported(tr!("chat template: {e:#}", "チャットテンプレート: {e:#}"))
            })?;
        Ok(Self {
            env,
            bos,
            eos,
            thinking: source.contains("enable_thinking"),
            short_ids: source.contains("length 9"),
            developer: source.contains("developer"),
            xhigh: source.contains("'xhigh'") && !source.contains("'high'"),
        })
    }

    /// 会話を、続きを生成できる形の文字列にする。`extra` はテンプレート独自の変数(推論の強さなど)。
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        extra: &Map<String, Value>,
    ) -> Result<String> {
        let mut ctx = Map::new();
        // 知らない変数は無視されるので、日付はどのモデルにも渡してよい
        ctx.insert("current_date".into(), today().into());
        ctx.extend(extra.clone());
        let mut messages = messages.clone();
        parse_arguments(&mut messages);
        if !self.developer {
            for m in messages.as_array_mut().into_iter().flatten() {
                if m["role"] == "developer" {
                    m["role"] = "system".into();
                }
            }
        }
        // ツールを呼んだだけの返事には本文がない。文字列として扱うテンプレート(Qwen3)のために空にする
        for m in messages.as_array_mut().into_iter().flatten() {
            if m["role"] == "assistant" && m.get("content").is_none_or(Value::is_null) {
                m["content"] = "".into();
            }
        }
        if self.short_ids {
            shorten_ids(&mut messages);
        }
        // 推論の指定は、テンプレートが知っている変数に読み替える。指定がないと推論しないモデル(Gemma 4)もある
        if self.thinking
            && let Some(e) = ctx.get("reasoning_effort")
        {
            let think = e != "none";
            if think {
                ctx.entry("enable_thinking").or_insert(true.into());
            } else {
                ctx.remove("reasoning_effort");
                ctx.insert("enable_thinking".into(), false.into());
            }
        }
        if self.xhigh {
            // OpenAI の API の値を、テンプレートが受け付ける値に読み替える
            match ctx.get("reasoning_effort").and_then(Value::as_str) {
                Some("high") => drop(ctx.insert("reasoning_effort".into(), "xhigh".into())),
                Some("minimal") => drop(ctx.insert("reasoning_effort".into(), "low".into())),
                _ => {}
            }
        }
        ctx.insert("messages".into(), messages);
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), true.into());
        ctx.insert("bos_token".into(), self.bos.as_str().into());
        ctx.insert("eos_token".into(), self.eos.as_str().into());
        self.env
            .get_template("chat")
            .and_then(|t| t.render(Serde(&ctx)))
            .map_err(|e| {
                Error::invalid(tr!(
                    "could not apply the chat template: {e:#}",
                    "チャットテンプレートを展開できません: {e:#}"
                ))
            })
    }
}

/// 1970-01-01 からの秒数(UTC)。
fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// 今日の日付(UTC)。`YYYY-MM-DD`。
fn today() -> String {
    date(now() / 86400)
}

/// Python の `strftime` のうち、テンプレートで使われる指定だけに対応する。
fn strftime(format: &str, secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let day = date(secs / 86400);
    let month = day[5..7].parse().map_or("", |m: usize| MONTHS[m - 1]);
    let part = |unit: u64, of: u64| format!("{:02}", secs / unit % of);
    [
        ("%Y", day[..4].to_owned()),
        ("%m", day[5..7].to_owned()),
        ("%d", day[8..].to_owned()),
        ("%B", month.to_owned()),
        ("%b", month.chars().take(3).collect()),
        ("%H", part(3600, 24)),
        ("%M", part(60, 60)),
        ("%S", part(1, 60)),
    ]
    .iter()
    .fold(format.to_owned(), |s, (k, v)| s.replace(k, v))
}

/// 1970-01-01 からの日数を暦の日付にする(Howard Hinnant の civil_from_days)。
fn date(days: u64) -> String {
    let z = days + 719468;
    let (era, doe) = (z / 146097, z % 146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + u64::from(m <= 2);
    format!("{y:04}-{m:02}-{:02}", doy - (153 * mp + 2) / 5 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(t: &str, messages: Value) -> Result<String> {
        ChatTemplate::new(t, "<b>".into(), "<e>".into())?.render(&messages, None, &Map::new())
    }

    #[test]
    fn json_matches_python() {
        let v = json!([{"arguments": {"b": "<日本>&'\"\n", "a": [1, 2.5, true, null, {}]}}]);
        let got = render("{{ bos_token }}{{ messages[0].arguments | tojson }}", v).unwrap();
        assert_eq!(
            got,
            r#"<b>{"b": "<日本>&'\"\n", "a": [1, 2.5, true, null, {}]}"#
        );
    }

    /// Mistral のテンプレートが使うもの。
    #[test]
    fn mistral_style_templates_work() {
        let t = "{% if messages[0].tool_calls[0].id|length != 9 %}{{ raise_exception('length 9') }}{% endif %}\
            {{ messages[0].tool_calls[0].id == messages[1].tool_call_id }}{{ eos_token }}{{ strftime_now('%Y') | length }}";
        let v = json!([{"tool_calls": [{"id": "call_0123456789abcdef"}]}, {"tool_call_id": "call_0123456789abcdef"}]);
        assert_eq!(render(t, v).unwrap(), "True<e>4");
        assert_eq!(short_id("abcDEF123"), "abcDEF123");
        assert_ne!(short_id("call_1"), short_id("call_2"));
        let at = 1_798_070_400 + 3600 * 5 + 7;
        assert_eq!(
            strftime("%d %B (%b) %Y-%m %H:%M:%S", at),
            "24 December (Dec) 2026-12 05:00:07"
        );
    }

    /// ツールを呼んだだけの返事は、`content` が null で届く。
    #[test]
    fn calls_without_text_are_accepted() {
        let t = "{{ messages[0].content | length }}{{ '</think>' in messages[0].content }}";
        for m in [
            json!({"role": "assistant"}),
            json!({"role": "assistant", "content": null}),
        ] {
            assert_eq!(render(t, json!([m])).unwrap(), "0False");
        }
    }

    #[test]
    fn reasoning_can_be_turned_off() {
        let t = "{% if enable_thinking is defined and enable_thinking is false %}off{% endif %}";
        let c = ChatTemplate::new(t, String::new(), String::new()).unwrap();
        let mut extra = Map::new();
        assert_eq!(c.render(&json!([]), None, &extra).unwrap(), "");
        extra.insert("reasoning_effort".into(), "none".into());
        assert_eq!(c.render(&json!([]), None, &extra).unwrap(), "off");
        // 指定がないと推論しないテンプレートでは、強さの指定が推論を始める
        let t = "{{ enable_thinking | default(false) }}";
        let c = ChatTemplate::new(t, String::new(), String::new()).unwrap();
        for (effort, want) in [("none", "False"), ("low", "True"), ("high", "True")] {
            extra.insert("reasoning_effort".into(), effort.into());
            assert_eq!(c.render(&json!([]), None, &extra).unwrap(), want);
        }
    }

    /// 知らない配布元のテンプレートが、いつまでも終わらなくても止まる。
    #[test]
    fn endless_templates_are_stopped() {
        let t = "{% for a in range(100000) %}{% for b in range(100000) %}{% set x = a * b %}{% endfor %}{% endfor %}";
        let start = std::time::Instant::now();
        assert!(matches!(render(t, json!([])), Err(Error::Invalid(_))));
        assert!(start.elapsed().as_secs() < 30);
        let t = "{% macro f() %}{{ f() }}{% endmacro %}{{ f() }}";
        assert!(render(t, json!([])).is_err());
    }

    #[test]
    fn string_arguments_become_values() {
        let v = json!([{"tool_calls": [{"function": {"arguments": "{\"k\": 3}"}}]}]);
        let t = "{{ messages[0].tool_calls[0].function.arguments.k + 1 }}";
        assert_eq!(render(t, v).unwrap(), "4");
    }

    /// Qwen のテンプレートは、OpenAI の API の役割と推論の強さの一部を受け付けない。
    #[test]
    fn names_the_template_does_not_know_are_translated() {
        let t = "{{ messages[0].role }} {{ reasoning_effort|default('xhigh') }} {{ enable_thinking|default(true) }}";
        let c = ChatTemplate::new(t, String::new(), String::new()).unwrap();
        for (effort, want) in [
            ("high", "system xhigh True"),
            ("minimal", "system low True"),
            ("medium", "system medium True"),
            ("none", "system xhigh False"),
        ] {
            let mut extra = Map::new();
            extra.insert("reasoning_effort".into(), effort.into());
            let got = c.render(&json!([{"role": "developer"}]), None, &extra);
            assert_eq!(got.unwrap(), want);
        }
    }

    #[test]
    fn generation_tags_do_nothing() {
        let t =
            "a {%- generation %} b {% endgeneration -%} c{% set generation = 1 %}{{ generation }}";
        assert_eq!(render(t, json!([])).unwrap(), "a b c1");
    }

    #[test]
    fn template_errors_are_reported() {
        let r = render("{{ raise_exception('だめ') }}", json!([]));
        assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("だめ")));
        assert!(render("{% if %}", json!([])).is_err());
    }

    #[test]
    fn dates() {
        for (d, want) in [
            (0, "1970-01-01"),
            (19782, "2024-02-29"),
            (20809, "2026-12-22"),
        ] {
            assert_eq!(date(d), want);
        }
    }
}
