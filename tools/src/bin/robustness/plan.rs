use inference_engine::json;

pub const MODELS: [&str; 4] = ["alpha", "beta", "third", "fourth"];
pub const CYCLES: [&str; 8] = [
    "alpha", "beta", "third", "fourth", "alpha", "beta", "third", "fourth",
];
pub const GROUPS: [&[usize]; 7] = [&[0, 1], &[2], &[3], &[4], &[5], &[6], &[7]];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Api {
    Chat,
    Responses,
    Messages,
}

impl Api {
    pub const ALL: [Self; 3] = [Self::Chat, Self::Responses, Self::Messages];
    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Responses => "responses",
            Self::Messages => "messages",
        }
    }
    pub fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            Self::Responses => "/v1/responses",
            Self::Messages => "/v1/messages",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub model: &'static str,
    pub api: Api,
    pub key: u8,
}

pub const PROBES: [Probe; 6] = [
    Probe {
        model: "alpha",
        api: Api::Chat,
        key: 1,
    },
    Probe {
        model: "alpha",
        api: Api::Responses,
        key: 2,
    },
    Probe {
        model: "beta",
        api: Api::Messages,
        key: 3,
    },
    Probe {
        model: "beta",
        api: Api::Chat,
        key: 4,
    },
    Probe {
        model: "third",
        api: Api::Responses,
        key: 5,
    },
    Probe {
        model: "fourth",
        api: Api::Messages,
        key: 6,
    },
];

#[derive(Clone, Debug)]
pub struct Job {
    pub cycle: usize,
    pub api: Api,
    pub ordinal: usize,
    pub cut: bool,
    pub busy: bool,
    pub tool: bool,
}

impl Job {
    pub fn model(&self) -> &'static str {
        CYCLES[self.cycle]
    }
    pub fn body(&self) -> String {
        let prompt = if self.busy {
            "List the integers from one to three hundred in order, without skipping any.".to_owned()
        } else if self.ordinal.is_multiple_of(7) {
            format!(
                "{} List the integers from one to two hundred in order.",
                " record".repeat(256)
            )
        } else if self.tool {
            "Use the weather tool to report the weather in Rome.".to_owned()
        } else {
            "List the integers from one to two hundred in order.".to_owned()
        };
        body(
            self.api,
            self.model(),
            &prompt,
            self.tool,
            if self.busy { 256 } else { 144 },
        )
    }
}

pub fn probe_body(probe: Probe) -> String {
    let prompt = format!(
        "Probe {}. {} List the integers from one to two hundred in order.",
        probe.key,
        " record".repeat(1152)
    );
    body(probe.api, probe.model, &prompt, false, 24)
}

fn body(api: Api, model: &str, prompt: &str, tool: bool, max_tokens: usize) -> String {
    let prompt = json::quote(prompt);
    let model = json::quote(model);
    match api {
        Api::Chat => {
            let tools = if tool {
                r#", "tools":[{"type":"function","function":{"name":"weather","description":"Report weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#
            } else {
                ""
            };
            format!(
                r#"{{"model":{model},"messages":[{{"role":"user","content":{prompt}}}],"max_tokens":{max_tokens},"temperature":0,"stream":true{tools}}}"#
            )
        }
        Api::Responses => format!(
            r#"{{"model":{model},"input":{prompt},"max_output_tokens":{max_tokens},"temperature":0,"stream":true}}"#
        ),
        Api::Messages => {
            let tools = if tool {
                r#", "tools":[{"name":"weather","description":"Report weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]"#
            } else {
                ""
            };
            format!(
                r#"{{"model":{model},"messages":[{{"role":"user","content":{prompt}}}],"max_tokens":{max_tokens},"temperature":0,"stream":true{tools}}}"#
            )
        }
    }
}

/// Each cycle contributes 25 requests per API, including its cold or restore
/// probes. First four cycles cut three per API, last four cut two per API.
pub fn jobs(cycle: usize, busy: bool) -> Vec<Job> {
    let mut jobs = Vec::new();
    let probes = PROBES.iter().filter(|p| p.model == CYCLES[cycle]).count();
    for api in Api::ALL {
        let reserved = PROBES
            .iter()
            .filter(|p| p.model == CYCLES[cycle] && p.api == api)
            .count();
        let cuts = if cycle < 4 { 3 } else { 2 };
        for ordinal in 0..(25 - reserved) {
            let cut = ordinal < cuts;
            let is_busy =
                busy && api == Api::Chat && ordinal == cuts && jobs.iter().all(|j: &Job| !j.busy);
            jobs.push(Job {
                cycle,
                api,
                ordinal,
                cut,
                busy: is_busy,
                tool: !cut && !is_busy && ordinal % 19 == 0,
            });
        }
    }
    debug_assert_eq!(jobs.len(), 75 - probes);
    jobs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_block_counts() {
        let mut complete = [0; 3];
        let mut cut = [0; 3];
        let mut total = 0;
        for (cycle, _) in CYCLES.iter().enumerate() {
            let jobs = jobs(cycle, cycle < 4);
            total += jobs.len() + PROBES.iter().filter(|p| p.model == CYCLES[cycle]).count();
            for (index, api) in Api::ALL.iter().enumerate() {
                let probes = PROBES
                    .iter()
                    .filter(|p| p.model == CYCLES[cycle] && p.api == *api)
                    .count();
                complete[index] += probes + jobs.iter().filter(|j| j.api == *api && !j.cut).count();
                cut[index] += jobs.iter().filter(|j| j.api == *api && j.cut).count();
            }
        }
        assert_eq!(total, 600);
        assert_eq!(complete, [180; 3]);
        assert_eq!(cut, [20; 3]);
        assert_eq!(PROBES.len(), 6);
    }
}
