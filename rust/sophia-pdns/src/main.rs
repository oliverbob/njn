use sophia_pdns::Client;

fn arg(args: &[String], i: usize) -> anyhow::Result<String> {
    args.get(i).cloned().ok_or_else(|| anyhow::anyhow!("missing argument #{i}"))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Cmd {
    Zones,
    Records,
    Add,
    Rm,
}

fn cmd_of(s: &str) -> Option<Cmd> {
    match s {
        "zones" => Some(Cmd::Zones),
        "records" => Some(Cmd::Records),
        "add" => Some(Cmd::Add),
        "rm" => Some(Cmd::Rm),
        _ => None,
    }
}

fn run(args: &[String]) -> anyhow::Result<()> {
    let c = Client::from_env();
    match cmd_of(&args[0]) {
        Some(Cmd::Zones) => {
            for z in c.list_zones()? {
                println!("{}\t{} rrsets", z.name, z.rrsets.len());
            }
        }
        Some(Cmd::Records) => {
            let zone = arg(args, 1)?;
            for r in c.list_records(&zone)? {
                for rec in &r.records {
                    println!("{}\t{}\t{}\t{}", r.name, r.rtype, r.ttl, rec.content);
                }
            }
        }
        Some(Cmd::Add) => {
            let zone = arg(args, 1)?;
            let name = arg(args, 2)?;
            let rtype = arg(args, 3)?;
            let content = arg(args, 4)?;
            let ttl = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3600);
            c.upsert_record(&zone, &name, &rtype, ttl, &content)?;
            println!("ok");
        }
        Some(Cmd::Rm) => {
            let zone = arg(args, 1)?;
            let name = arg(args, 2)?;
            let rtype = arg(args, 3)?;
            c.delete_record(&zone, &name, &rtype)?;
            println!("ok");
        }
        None => usage(),
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: sophia-pdns <command>

commands:
  zones                                  list zones
  records <zone>                        list RRsets in a zone
  add <zone> <name> <type> <content> [ttl]   upsert a record
  rm <zone> <name> <type>               delete a record

env: POWERDNS_API_URL, POWERDNS_API_KEY"
    );
    std::process::exit(2)
}