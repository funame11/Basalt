use super::*;
use crate::worker::Core;
use densil_engine::{Limits, MockBackend};
use densil_format::tokenizer::TokenizerSpec;

use densil_sched::{
    Canceller, Config, Constraint, Event, Id, Request, Scheduler, Speculation, timing::StepTimes,
};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Instant;

const SPECIAL: [&str; 5] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|go|>"];

fn tokenizer() -> Tokenizer {
    let mut next = 0x100;
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|b| {
            let shown = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
            let c = if shown { u32::from(b) } else { next };
            next += u32::from(!shown);
            char::from_u32(c).unwrap().to_string()
        })
        .collect();
    tokens.extend(SPECIAL.map(String::from));
    let spec = TokenizerSpec {
        pre: "inkling2".into(),
        types: (0..tokens.len())
            .map(|i| if i < 256 { 1 } else { 3 })
            .collect(),
        tokens,
        stops: vec![259],
        ..Default::default()
    };
    Tokenizer::new(&spec).unwrap()
}

/// `<|go|>` より前に書かれた文章を、そのまま答える。
fn echo(h: &[u32]) -> u32 {
    let Some(go) = h.iter().position(|&t| t == 260) else {
        return u32::from(b'x');
    };
    h[..go].get(h.len() - go - 1).copied().unwrap_or(259)
}

struct Mock {
    b: MockBackend,
    s: Scheduler,
    pause: Duration,
    /// この回数だけ進めると壊れる。
    breaks: Option<u32>,
}

impl Core for Mock {
    fn submit(&mut self, r: Request, c: Option<Box<dyn Constraint>>) -> Result<Id> {
        self.s.submit_with(r, c)
    }
    fn step(&mut self) -> Result<Vec<Event>> {
        std::thread::sleep(self.pause);
        if let Some(n) = &mut self.breaks {
            *n = n
                .checked_sub(1)
                .ok_or_else(|| Error::Engine("故障".into()))?;
        }
        self.s.step(&mut self.b)
    }
    fn is_idle(&self) -> bool {
        self.s.is_idle()
    }
    fn is_full(&self) -> bool {
        self.s.is_full()
    }
    fn canceller(&self) -> Canceller {
        self.s.canceller()
    }
    fn snapshot(&self) -> Result<Snapshot> {
        let used = self.s.kv_used();
        Ok(Snapshot {
            counters: self.s.counters(),
            active: self.s.active(),
            waiting: self.s.waiting(),
            kv: [(used.0, 64), (used.1, 64)],
            ..Snapshot::default()
        })
    }
}

struct Server {
    http: Option<Http>,
    metrics: Arc<Metrics>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl Server {
    fn new(pause_ms: u64, max_waiting: usize, breaks: Option<u32>) -> Self {
        let l = Limits {
            vocab: 261,
            context: 2048,
            max_batch: 64,
            max_picks: 32,
            max_seqs: 8,
            global_blocks: 64,
            local_blocks: 64,
            window: 300,
            states: 0,
            saved_states: 0,
            draft: None,
        };
        let b = MockBackend::new(l, Box::new(echo), Box::new(|_| Duration::from_millis(1)));
        let times = StepTimes::new(vec![0.001; 64], 0.0);
        let c = Config {
            max_active: 2,
            max_waiting,
            // 1 ステップに 1 トークンだけ進め、`pause_ms` で長さを決められるようにする
            speculation: Speculation::Off,
            ..Config::default()
        };
        let mut m = Mock {
            s: Scheduler::new(&b, c, times),
            b,
            pause: Duration::from_millis(pause_ms),
            breaks,
        };
        let (client, from) = Client::new(&m);
        let source = "{{ messages[-1].content }}<|go|>";
        let chat = ChatTemplate::new(source, String::new(), String::new()).unwrap();
        let mut app = App::new("m".into(), tokenizer(), Some(chat), [261, 2048], client);
        app.defaults = Sampling::GREEDY;
        let metrics = app.metrics.clone();
        let http = Http::start(Arc::new(app), "127.0.0.1:0".parse().unwrap()).unwrap();
        let shared = metrics.clone();
        let worker = std::thread::spawn(move || worker::run(&mut m, from, &shared));
        Self {
            http: Some(http),
            metrics,
            worker: Some(worker),
        }
    }

    fn open(&self, head: &str, body: &str) -> TcpStream {
        let mut s = TcpStream::connect(self.http.as_ref().unwrap().address).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let n = body.len();
        // HTTP/1.0 なら、応答は分割されず、接続の終わりまで続く
        write!(
            s,
            "{head} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {n}\r\n\r\n{body}"
        )
        .unwrap();
        s
    }
    fn send(&self, head: &str, body: &str) -> (u16, String) {
        let mut s = String::new();
        self.open(head, body).read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap();
        (
            head.split(' ').nth(1).unwrap().parse().unwrap(),
            body.into(),
        )
    }
    fn chat(&self, content: &str, more: Value) -> (u16, Value) {
        let (code, s) = self.send("POST /v1/chat/completions", &body(content, more));
        (code, serde_json::from_str(&s).unwrap())
    }
    /// 逐次の応答の、`data:` の中身。
    fn stream(&self, content: &str, more: Value) -> Vec<Value> {
        let mut more = more;
        more["stream"] = true.into();
        let (code, s) = self.send("POST /v1/chat/completions", &body(content, more));
        assert_eq!(code, 200, "{s}");
        let mut v: Vec<&str> = s.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(v.pop(), Some("[DONE]"));
        v.iter().map(|s| serde_json::from_str(s).unwrap()).collect()
    }
    fn wait(&self, what: &str) {
        let t = Instant::now();
        while !self.metrics.render().contains(what) {
            assert!(
                t.elapsed() < Duration::from_secs(20),
                "{what}\n{}",
                self.metrics.render()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn stop(mut self) -> Result<()> {
        self.http = None;
        self.worker.take().unwrap().join().unwrap()
    }
}

fn body(content: &str, more: Value) -> String {
    let mut b = json!({"model": "m", "messages": [{"role": "user", "content": content}]});
    for (k, v) in more.as_object().unwrap() {
        b[k] = v.clone();
    }
    b.to_string()
}

const TALK: &str = " to=self<|message|>考え中<|eom|><|start|>assistant to=commentary<|message|>調べます<|eom|><|start|>assistant to=user<|message|>答え END 残り";
const CALLS: &str = " to=self<|message|>t<|eom|><|start|>assistant to=add<|message|><atem:function_calls>\n<atem:invoke name=\"add\">\n<atem:parameter name=\"a\">1</atem:parameter>\n<atem:parameter name=\"s\">x\"y</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=add<|message|><atem:function_calls>\n<atem:invoke name=\"add\">\n<atem:parameter name=\"a\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

fn tools() -> Value {
    json!({"tools": [{"type": "function", "function": {"name": "add", "parameters": {"type": "object",
        "properties": {"a": {"type": "integer"}, "s": {"type": "string"}}, "required": ["a"]}}}]})
}

#[test]
fn answers_whole_and_streamed_alike() {
    let s = Server::new(0, 8, None);
    let (code, v) = s.chat(TALK, json!({}));
    assert_eq!(code, 200, "{v}");
    let m = &v["choices"][0]["message"];
    assert_eq!(m["content"], "調べます\n\n答え END 残り");
    assert_eq!(m["reasoning_content"], "考え中");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let n = tokenizer().encode(TALK).unwrap().len();
    assert_eq!(v["usage"]["completion_tokens"], n + 1);
    assert_eq!(v["usage"]["prompt_tokens"], n + 1);

    let more = json!({"stop": "END", "stream_options": {"include_usage": true}, "mode": "fast"});
    let v = s.stream(TALK, more);
    let join = |k: &str| -> String {
        let all = v
            .iter()
            .filter_map(|c| c["choices"][0]["delta"][k].as_str());
        all.collect()
    };
    assert_eq!(join("content"), "調べます\n\n答え ");
    assert_eq!(join("reasoning_content"), "考え中");
    let [.., end, usage] = &v[..] else { panic!() };
    assert_eq!(end["choices"][0]["finish_reason"], "stop");
    assert!(usage["usage"]["completion_tokens"].as_u64() < Some(n as u64));
    assert_eq!(end["warnings"], json!([fast_warning()]));

    let (code, v) = s.chat(TALK, json!({"max_tokens": 3}));
    assert_eq!(
        (code, &v["choices"][0]["finish_reason"]),
        (200, &json!("length"))
    );
    let (code, v) = s.send(
        "POST /v1/completions",
        r#"{"prompt": "abc", "max_tokens": 4}"#,
    );
    let v: Value = serde_json::from_str(&v).unwrap();
    assert_eq!((code, &v["choices"][0]["text"]), (200, &json!("xxxx")));
    s.stop().unwrap();
}

#[test]
fn calls_tools_and_keeps_to_the_schema() {
    let s = Server::new(0, 8, None);
    let (_, v) = s.chat(CALLS, tools());
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "tool_calls", "{v}");
    assert_eq!(c["message"]["content"], Value::Null);
    let calls = c["message"]["tool_calls"].as_array().unwrap();
    let args = |i: usize| -> Value {
        serde_json::from_str(calls[i]["function"]["arguments"].as_str().unwrap()).unwrap()
    };
    assert_eq!(
        (args(0), args(1)),
        (json!({"a": 1, "s": "x\"y"}), json!({"a": 2}))
    );
    assert_ne!(calls[0]["id"], calls[1]["id"]);

    let v = s.stream(CALLS, tools());
    let mut got = [String::new(), String::new()];
    for c in v
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0))
    {
        got[c["index"].as_u64().unwrap() as usize] += c["function"]["arguments"].as_str().unwrap();
    }
    assert_eq!(serde_json::from_str::<Value>(&got[0]).unwrap(), args(0));
    assert_eq!(serde_json::from_str::<Value>(&got[1]).unwrap(), args(1));

    let schema = json!({"type": "object", "properties": {"a": {"enum": [1, 2]}}, "required": ["a"], "additionalProperties": false});
    let f = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}});
    let (_, v) = s.chat(" to=user<|message|>{\"a\": 7}", f);
    let text = v["choices"][0]["message"]["content"].as_str().unwrap();
    let v: Value = serde_json::from_str(text).unwrap();
    assert!(v == json!({"a": 1}) || v == json!({"a": 2}), "{v}");
}

#[test]
fn refuses_what_it_cannot_do() {
    let s = Server::new(0, 8, None);
    for more in [
        json!({"n": 2}),
        json!({"logprobs": true}),
        json!({"presence_penalty": 0.5}),
        json!({"logit_bias": {"1": 5}}),
        json!({"temperature": -1}),
        json!({"max_tokens": 0}),
        json!({"mode": "turbo"}),
        json!({"tool_choice": "required"}),
        json!({"messages": []}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}),
        json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "nothing"}}}}),
    ] {
        let (code, v) = s.chat("x", more.clone());
        assert_eq!(code, 400, "{more} {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }
    let (code, _) = s.chat(&"x".repeat(2048), json!({}));
    assert_eq!(code, 400);
    // 何も変えない指定は受け付ける
    let same =
        json!({"n": 1, "logprobs": false, "presence_penalty": 0, "logit_bias": {}, "tools": null});
    assert_eq!(s.chat("x", same).0, 200);
    assert_eq!(s.send("POST /v1/chat/completions", "{").0, 400);
    assert_eq!(s.send("GET /nothing", "").0, 404);
    assert_eq!(s.send("GET /health", "").0, 200);
    let get = |host: &str| {
        s.send(&format!("GET /health HTTP/1.0\r\nHost: {host}\r\nX:"), "")
            .0
    };
    assert_eq!(
        (get("localhost:80"), get("[::1]"), get("evil.example")),
        (200, 200, 403)
    );
}

#[test]
fn a_dropped_connection_frees_its_request() {
    let s = Server::new(10, 1, None);
    let long = "x".repeat(1000);
    let start = |stream: bool| {
        s.open(
            "POST /v1/chat/completions",
            &body(&long, json!({"stream": stream})),
        )
    };
    // 2 つを進め、1 つを待たせると、次は断られる
    let (a, b) = (start(true), start(false));
    s.wait("densil_requests_active 2");
    let c = start(true);
    s.wait("densil_requests_waiting 1");
    let (code, v) = s.chat("x", json!({}));
    assert_eq!(code, 503, "{v}");
    drop((a, b, c));
    s.wait("densil_requests_total{outcome=\"cancelled\"} 3");
    s.wait("densil_requests_active 0");
    assert_eq!(s.chat("ok", json!({})).0, 200);
    s.stop().unwrap();
}

#[test]
fn a_broken_engine_ends_every_request_with_an_error() {
    let s = Server::new(1, 8, Some(20));
    let (code, v) = s.chat(&"x".repeat(1000), json!({}));
    assert_eq!((code, &v["error"]["type"]), (500, &json!("server_error")));
    assert!(s.stop().is_err());
}

#[test]
fn stops_even_while_answering() {
    let s = Server::new(10, 8, None);
    let _open = s.open(
        "POST /v1/chat/completions",
        &body(&"x".repeat(1500), json!({"stream": true})),
    );
    s.wait("densil_requests_active 1");
    let t = Instant::now();
    s.stop().unwrap();
    assert!(t.elapsed() < GRACE * 3);
}
