use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::{env, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);
    let mut messages = vec![
        json!({"role": "user", "content": args.prompt})
    ];
    let mut is_completed = false;
    // TOOLS:
    let bash_tool = json!(
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                    "type": "string",
                    "description": "The command to execute"
                    }
                }
                }
            }
        }
    );
    let write_tool = json!(
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                    },
                    "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                    }
                }
                }
            }
        }
    );
    let read_tool = json!(
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
                }
            }
        }
    );
    let client = Client::with_config(config);
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");
    
    // AGENT LOOP:
    #[allow(unused_variables)]
    while !is_completed {
        let response: Value = client
            .chat()
            .create_byot(json!({
                "messages": messages,
                            "model": "anthropic/claude-haiku-4.5",
                "tools": [
                    read_tool,write_tool,bash_tool
                ],
            }))
            .await?;
        messages.push(response["choices"][0]["message"].clone());
        // TODO: Uncomment the lines below to pass the first stage
        if response["choices"][0]["message"]["tool_calls"].is_array() {
            let function_name = response["choices"][0]["message"]["tool_calls"][0]["function"]["name"].as_str().unwrap();
            let function_args = response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap();
            let tool_call_id = response["choices"][0]["message"]["tool_calls"][0]["id"].as_str().unwrap();
            // Execute system read command from file_path from function_args json string
            match function_name {
                "Read" => {
                        // eprintln!("OK");
                        let functions_args_json = serde_json::from_str::<Value>(function_args)?;
                        let file_path = functions_args_json["file_path"].as_str().unwrap();
                        let output = std::process::Command::new("cat")
                        .arg(file_path)
                        .output()?;
                    let output_str = String::from_utf8_lossy(&output.stdout);
                    // eprintln!("OK");
                    messages.push(json!(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": output_str
                        }
                    ));
                }
                "Write" => {
                    let functions_args_json = serde_json::from_str::<Value>(function_args)?;
                    let file_path = functions_args_json["file_path"].as_str().unwrap();
                    let content = functions_args_json["content"].as_str().unwrap();

                    if let Some(parent) = std::path::Path::new(file_path).parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(file_path, content)?;
                    
                    messages.push(json!(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                        "content": content
                        }
                    )); 
                }
                "Bash" => {
                    let functions_args_json = serde_json::from_str::<Value>(function_args)?;
                    let command = functions_args_json["command"].as_str().unwrap();
                    
                    // Use 'sh -c' to allow for pipes, redirects, and shell built-ins
                    let output = std::process::Command::new("sh")
                        .arg("-c")
                        .arg(command)
                        .output()?;
                        
                    // Combine stdout and stderr to give the model full context if something fails
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let combined_output = format!("{}{}", stdout, stderr);

                    messages.push(json!(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": combined_output
                        }
                    ));
                }
                _ => {
                    eprintln!("Unknown function: {}", function_name);
                }
            }
        }
        else {
            let message = response["choices"][0]["message"]["content"].as_str().unwrap();
            println!("{}", message);
            is_completed = true;
        }
    }

    Ok(())
}
