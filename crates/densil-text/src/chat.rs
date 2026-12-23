//! チャットテンプレート(Hugging Face の Jinja)の展開。

use densil_core::{Error, Result, tr};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind};
use serde_json::{Map, Value};

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    /// テンプレートが `developer` の役割を知っているか。
    developer: bool,
    /// 推論の強さの最大が `high` ではなく `xhigh` か。
    xhigh: bool,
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
    pub fn new(source: &str, bos: String) -> Result<Self> {
        let mut env = Environment::new();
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
        env.add_template_owned("chat", drop_generation_tags(source))
            .map_err(|e| {
                Error::unsupported(tr!("chat template: {e:#}", "チャットテンプレート: {e:#}"))
            })?;
        Ok(Self {
            env,
            bos,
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
        if self.xhigh {
            // OpenAI の API の値を、テンプレートが受け付ける値に読み替える
            match ctx.get("reasoning_effort").and_then(Value::as_str) {
                Some("high") => drop(ctx.insert("reasoning_effort".into(), "xhigh".into())),
                Some("minimal") => drop(ctx.insert("reasoning_effort".into(), "low".into())),
                Some("none") => {
                    ctx.remove("reasoning_effort");
                    ctx.insert("enable_thinking".into(), false.into());
                }
                _ => {}
            }
        }
        ctx.insert("messages".into(), messages);
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), true.into());
        ctx.insert("bos_token".into(), self.bos.as_str().into());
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

/// 今日の日付(UTC)。`YYYY-MM-DD`。
fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    date(secs / 86400)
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
        ChatTemplate::new(t, "<b>".into())?.render(&messages, None, &Map::new())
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
        let c = ChatTemplate::new(t, String::new()).unwrap();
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
