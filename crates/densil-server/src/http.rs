//! HTTP の入口と、応答の組み立て。

use crate::App;
use crate::api::{self, Order};
use crate::output::{Assembler, Delta};
use crate::worker::{Reply, Ticket, stop_name};
use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use densil_core::{Error, Result, pick, tr};
use densil_sched::Summary;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// 本文の大きさの上限。
const BODY: usize = 16 << 20;

/// `local` なら、この PC の名前で呼ばれたときだけ応じる。別のサイトのページが、名前解決を
/// すり替えてこのサーバーを読むのを防ぐ。
pub fn router(app: Arc<App>, local: bool) -> Router {
    let r = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completion))
        .fallback(|| async {
            error(
                StatusCode::NOT_FOUND,
                pick("there is no such endpoint", "そのような入口はありません"),
            )
        })
        .layer(DefaultBodyLimit::max(BODY))
        .with_state(app);
    match local {
        true => r.layer(from_fn(only_local)),
        false => r,
    }
}

async fn only_local(r: Request, next: Next) -> Response {
    let host = r.headers().get(header::HOST).and_then(|h| h.to_str().ok());
    let name = host.map(|h| match h.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => h,
    });
    match name {
        None | Some("localhost" | "127.0.0.1" | "[::1]") => next.run(r).await,
        _ => error(
            StatusCode::FORBIDDEN,
            pick(
                "only localhost names are accepted",
                "localhost 以外の名前では使えません",
            ),
        ),
    }
}

fn error(code: StatusCode, m: &str) -> Response {
    (code, axum::Json(error_body(code, m))).into_response()
}

fn error_body(code: StatusCode, m: &str) -> Value {
    let kind = match code.is_client_error() {
        true => "invalid_request_error",
        false => "server_error",
    };
    json!({"error": {"message": m, "type": kind, "param": null, "code": null}})
}

fn refused(e: &Error) -> Response {
    let code = match e {
        Error::Invalid(_) | Error::Unsupported(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error(code, &e.to_string())
}

/// 計算エンジンが動かなくなると、プロセスごと終わる。
async fn health() -> Response {
    axum::Json(json!({"status": "ok"})).into_response()
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    let kind = [(
        header::CONTENT_TYPE,
        "text/plain; version=0.0.4; charset=utf-8",
    )];
    (kind, app.metrics.render()).into_response()
}

async fn models(State(app): State<Arc<App>>) -> Response {
    let m =
        json!({"id": app.name, "object": "model", "created": app.started, "owned_by": "densil"});
    axum::Json(json!({"object": "list", "data": [m]})).into_response()
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    serve(app, headers, body, true).await
}

async fn completion(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    serve(app, headers, body, false).await
}

async fn serve(app: Arc<App>, headers: HeaderMap, body: Bytes, chat: bool) -> Response {
    // ほかのサイトのページは、許可なしには JSON と名乗って送れない
    let kind = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    if !kind.is_some_and(|k| {
        k.trim_start()
            .to_ascii_lowercase()
            .starts_with("application/json")
    }) {
        let m = pick(
            "Content-Type must be application/json",
            "Content-Type は application/json にしてください",
        );
        return error(StatusCode::UNSUPPORTED_MEDIA_TYPE, m);
    }
    let body: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return error(
                StatusCode::BAD_REQUEST,
                &tr!(
                    "cannot read the body as JSON: {e}",
                    "JSON として読めません: {e}"
                ),
            );
        }
    };
    let a = app.clone();
    let order = tokio::task::spawn_blocking(move || match chat {
        true => api::chat(&a, body),
        false => api::completion(&a, body),
    });
    let order = match order.await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => return refused(&e),
        Err(_) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                pick("the request failed", "リクエストの処理に失敗しました"),
            );
        }
    };
    let Order {
        request,
        constraint,
        assembler,
        stream,
        usage,
        warnings,
    } = order;
    let stops = request.params.stops.clone();
    let mut ticket = app.client.submit(request, constraint);
    match ticket.next().await {
        Reply::Accepted => {}
        Reply::Refused(e) => return refused(&e),
        Reply::Busy => {
            let m = pick(
                "too many requests are waiting",
                "待っているリクエストが上限に達しています",
            );
            let r = error(StatusCode::SERVICE_UNAVAILABLE, m);
            return ([(header::RETRY_AFTER, "5")], r).into_response();
        }
        r => return error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{r:?}")),
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let answer = Answer {
        id: format!(
            "{}-{:016x}",
            if chat { "chatcmpl" } else { "cmpl" },
            app.fresh()
        ),
        call: app.fresh(),
        created: now.map_or(0, |d| d.as_secs()),
        model: app.name.clone(),
        chat,
        warnings,
    };
    let work = Work {
        ticket,
        assembler,
        stops,
        generated: 0,
    };
    match stream {
        true => streamed(answer, work, usage),
        false => whole(answer, work).await,
    }
}

/// 応答に共通の項目。
struct Answer {
    id: String,
    /// 呼び出しの番号の元になる乱数。
    call: u64,
    created: u64,
    model: String,
    chat: bool,
    warnings: Vec<String>,
}

struct Work {
    ticket: Ticket,
    assembler: Assembler,
    stops: Vec<u32>,
    generated: u32,
}

enum Next1 {
    Deltas(Vec<Delta>),
    /// 終わり方と、残りの差分。
    End(Vec<Delta>, &'static str, Option<Summary>),
}

impl Work {
    /// 次の差分か、終わりを待つ。
    async fn next(&mut self) -> Result<Next1> {
        loop {
            match self.ticket.next().await {
                Reply::Token(o) => {
                    self.generated += 1;
                    let end = self.stops.contains(&o.token);
                    let d = self.assembler.push(o.token, end)?;
                    if self.assembler.is_cut() {
                        // 残りは要らない。受け取り口を捨てると、推論も止まる
                        return Ok(Next1::End(d, "stop", None));
                    }
                    if !d.is_empty() {
                        return Ok(Next1::Deltas(d));
                    }
                }
                Reply::Done(s) => {
                    let mut why = stop_name(s.stop);
                    if why == "error" {
                        return Err(Error::Engine(
                            pick(
                                "the output constraint could not continue",
                                "出力の制約を続けられませんでした",
                            )
                            .into(),
                        ));
                    }
                    if why == "stop" && self.assembler.calls > 0 {
                        why = "tool_calls";
                    }
                    return Ok(Next1::End(self.assembler.finish()?, why, Some(s)));
                }
                Reply::Failed(m) => return Err(Error::Engine(m)),
                r => {
                    return Err(Error::Engine(tr!(
                        "unexpected reply {r:?}",
                        "予想外の返事 {r:?}"
                    )));
                }
            }
        }
    }
}

impl Answer {
    fn call_id(&self, index: usize) -> String {
        format!("call_{:016x}", self.call.wrapping_add(index as u64))
    }

    fn body(&self, object: &str, choices: Value) -> Value {
        let mut v = json!({"id": self.id, "object": object, "created": self.created, "model": self.model,
            "choices": choices});
        if !self.warnings.is_empty() {
            v["warnings"] = json!(self.warnings);
        }
        v
    }

    fn chunk(&self, delta: Value, why: Option<&str>) -> Value {
        match self.chat {
            true => self.body(
                "chat.completion.chunk",
                json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": why}]),
            ),
            false => self.body(
                "text_completion",
                json!([{"index": 0, "text": delta.get("content").cloned().unwrap_or("".into()),
                    "logprobs": null, "finish_reason": why}]),
            ),
        }
    }

    fn delta(&self, d: Delta) -> Value {
        match d {
            Delta::Reasoning(t) => json!({"reasoning_content": t}),
            Delta::Content(t) => json!({"content": t}),
            Delta::Call { index, name } => {
                json!({"tool_calls": [{"index": index, "id": self.call_id(index), "type": "function",
                    "function": {"name": name, "arguments": ""}}]})
            }
            Delta::Arguments { index, text } => {
                json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]})
            }
        }
    }
}

fn usage(w: &Work, prompt: u32, reused: u32) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": w.generated, "total_tokens": prompt + w.generated,
        "prompt_tokens_details": {"cached_tokens": reused},
        "completion_tokens_details": {"reasoning_tokens": w.assembler.reasoning_tokens}})
}

async fn whole(a: Answer, mut w: Work) -> Response {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<[String; 2]> = Vec::new();
    let (why, sum) = loop {
        let (d, end) = match w.next().await {
            Ok(Next1::Deltas(d)) => (d, None),
            Ok(Next1::End(d, why, sum)) => (d, Some((why, sum))),
            Err(e) => return refused(&e),
        };
        for d in d {
            match d {
                Delta::Reasoning(t) => reasoning += &t,
                Delta::Content(t) => content += &t,
                Delta::Call { name, .. } => calls.push([name, String::new()]),
                Delta::Arguments { index, text } => calls[index][1] += &text,
            }
        }
        if let Some(e) = end {
            break e;
        }
    };
    let choice = if a.chat {
        let mut m = json!({"role": "assistant", "content": content, "refusal": null});
        if content.is_empty() && !calls.is_empty() {
            m["content"] = Value::Null;
        }
        if !reasoning.is_empty() {
            m["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            let all = calls.iter().enumerate().map(|(i, [name, arguments])| {
                json!({"id": a.call_id(i), "type": "function",
                    "function": {"name": name, "arguments": arguments}})
            });
            m["tool_calls"] = all.collect();
        }
        json!({"index": 0, "message": m, "logprobs": null, "finish_reason": why})
    } else {
        json!({"index": 0, "text": content, "logprobs": null, "finish_reason": why})
    };
    let object = if a.chat {
        "chat.completion"
    } else {
        "text_completion"
    };
    let mut v = a.body(object, json!([choice]));
    v["usage"] = usage(&w, w.ticket.prompt, sum.map_or(0, |s| s.reused));
    axum::Json(v).into_response()
}

fn streamed(a: Answer, w: Work, with_usage: bool) -> Response {
    struct Flow {
        a: Answer,
        w: Work,
        ready: VecDeque<String>,
        ended: bool,
    }
    let mut ready = VecDeque::new();
    if a.chat {
        let first = json!({"role": "assistant", "content": ""});
        ready.push_back(a.chunk(first, None).to_string());
    }
    let flow = Flow {
        a,
        w,
        ready,
        ended: false,
    };
    // 接続が切れると流れごと捨てられ、受け取り口が推論を取り消す
    let s = futures_util::stream::unfold(flow, move |mut f| async move {
        loop {
            if let Some(t) = f.ready.pop_front() {
                return Some((Ok::<_, Infallible>(Event::default().data(t)), f));
            }
            if f.ended {
                return None;
            }
            match f.w.next().await {
                Ok(Next1::Deltas(d)) => {
                    let all = d
                        .into_iter()
                        .map(|d| f.a.chunk(f.a.delta(d), None).to_string());
                    f.ready.extend(all);
                }
                Ok(Next1::End(d, why, sum)) => {
                    let all = d
                        .into_iter()
                        .map(|d| f.a.chunk(f.a.delta(d), None).to_string());
                    f.ready.extend(all);
                    f.ready
                        .push_back(f.a.chunk(json!({}), Some(why)).to_string());
                    if with_usage {
                        let object = match f.a.chat {
                            true => "chat.completion.chunk",
                            false => "text_completion",
                        };
                        let mut v = f.a.body(object, json!([]));
                        v["usage"] = usage(&f.w, f.w.ticket.prompt, sum.map_or(0, |s| s.reused));
                        f.ready.push_back(v.to_string());
                    }
                    f.ready.push_back("[DONE]".into());
                    f.ended = true;
                }
                Err(e) => {
                    let v = error_body(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
                    f.ready.push_back(v.to_string());
                    f.ended = true;
                }
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}
