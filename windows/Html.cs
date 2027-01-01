using System.Globalization;
using System.Net;
using System.Text;

namespace TinyAsr.Benchmark;

internal sealed partial class Report
{
    string Html()
    {
        static string E(string? value) => WebUtility.HtmlEncode(value) ?? "";
        static string N(double value, int digits = 2) => value.ToString($"N{digits}", CultureInfo.GetCultureInfo("de-DE"));
        static string Color(Summary x) => x.Engine == "Rust" ? "rust" : x.CudaProjections > 0 ? "cuda" : "cpu";
        var bars = new StringBuilder();
        var table = new StringBuilder();
        var details = new StringBuilder();
        double maximum = Summaries.Max(r => r.AudioPerSecond);
        foreach (var m in Summaries)
        {
            var width = (m.AudioPerSecond * 100 / maximum).ToString("F2", CultureInfo.InvariantCulture);
            bars.Append($"""
                <div class="bar {Color(m)}"><strong>{E(m.Engine)}</strong><div><i style="width:{width}%"></i></div>
                <b>{N(m.AudioPerSecond)}×</b><span>{N(m.RustRatio)}×</span></div>
                """);
            table.Append($"""
                <tr class="{Color(m)}"><td><em></em>{E(m.Engine)}</td><td>{N(m.Seconds)} s</td>
                <td>{N(m.Wer)} % <small>({m.Errors}/{m.Words})</small></td>
                <td>{N(m.MedianFinishMs,1)}</td><td>{N(m.MaxFinishMs,1)}</td><td>{N(m.MedianPushP95Ms,1)}</td>
                <td>{N(m.MaxPushMs,1)}</td><td>{m.Partials}</td><td>{(m.CudaProjections > 0 ? N(m.CudaProjections,0) : "–")}</td></tr>
                """);
        }
        foreach (var clip in Rows.GroupBy(r => (r.Round, r.Clip)))
        {
            var first = clip.First();
            details.Append($"<details><summary>{E(first.Clip)} <small> &nbsp; {N(first.Samples / 16000d)} s · Lauf {first.Round}</small></summary>");
            details.Append($"<div class='trans'><b>Referenz</b><span>{E(first.Reference)}</span></div>");
            foreach (var r in clip.OrderBy(r => Summaries.FindIndex(s => s.Engine == r.Engine)))
                details.Append($"<div class='trans'><b>{E(r.Engine)}<small>{N(r.Timing.TotalUs / 1e6)} s · {r.Errors} Fehler</small></b><span>{E(r.Timing.Text)}</span></div>");
            details.Append("</details>");
        }
        string status = CudaError == null ? $"CUDA · {E(Gpu)}" : $"CUDA ohne Wert · {E(Gpu)} {E(CudaError)}";
        return $$"""
        <!doctype html>
        <html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
        <title>TinyASR.NET · Live-Benchmark</title>
        <style>
        *{box-sizing:border-box}
        body{margin:0;background:#f3f6f9;color:#142838;font:15px/1.53 "Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
        header{background:#101c2a;color:#eef6fa;padding:30px 0 42px}
        main,header section{width:min(1150px,93%);margin:auto}
        nav{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;color:#a6bbc9;font-size:13px}
        nav b{color:#5ce7cc;letter-spacing:1.9px;font-size:14px}
        h1{margin:24px 0 5px;line-height:1.16;font-size:clamp(28px,5vw,47px);letter-spacing:-.04em}
        header p{color:#b4cad8;margin:0}header div{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
        header div span{border:1px solid #375063;border-radius:6px;padding:4px 11px;font-size:13px}
        main{margin-top:-17px;padding-bottom:50px}
        article{background:#fff;border:1px solid #dde5ec;border-radius:15px;padding:clamp(15px,3vw,30px);margin-bottom:18px}
        h2{margin:0 0 14px;letter-spacing:-.03em;font-size:22px}
        p,small,footer{color:#516677}small{font-size:12px;font-weight:400}
        p{margin:12px 0 0;font-size:14px}footer{font-size:13px}a{color:#175ba0}
        .bar{display:grid;grid-template-columns:130px 1fr 86px 82px;align-items:center;gap:16px;margin:12px 0}
        .bar>div{height:20px;background:#eef2f6;border-radius:5px}
        .bar i{display:block;height:100%;border-radius:5px;background:var(--ink)}.bar b,.bar span{text-align:right}
        .bar strong{font-weight:600}.bar.head{font-size:12px;color:#516677}
        .cpu{--ink:#3474d1}.cuda{--ink:#009481}.rust{--ink:#d76635}
        .scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
        td,th{padding:10px 9px;border-bottom:1px solid #e8edf2;text-align:right}
        th{font-weight:600;color:#516677;font-size:12px}td:first-child,th:first-child{text-align:left;padding-left:0;font-weight:600}
        em{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ink);margin-right:8px}
        details{border-top:1px solid #e8edf2}summary{cursor:pointer;padding:12px 0;font-weight:600}
        .trans{display:grid;grid-template-columns:150px 1fr;gap:16px;padding:12px;background:#f5f8fa;margin-bottom:6px;border-radius:7px}
        .trans small{display:block}.trans span{overflow-wrap:anywhere}
        @media(max-width:600px){
          .bar{grid-template-columns:90px 1fr 57px 49px;font-size:12px;gap:5px}
          .bar.head{font-size:10px}.trans{grid-template-columns:1fr;gap:5px}
        }
        @media print{body{background:white}header{background:white;color:#101c2a}article{break-inside:avoid}
          .bar i{print-color-adjust:exact}table{font-size:11px}td,th{padding:4px}
        }
        </style></head>
        <body><header><section><nav><b>48DESIGN</b><span>{{Started:dd.MM.yyyy · HH:mm}} Uhr</span></nav>
        <h1>TinyASR.NET · Live-Benchmark</h1>
        <p>{{Clips}} deutsche Aufnahmen · {{N(AudioSeconds)}} s Audio pro Durchlauf · Durchläufe {{Rounds}} · Beam 4 · 100-ms-Pakete</p>
        <div><span>{{E(Cpu)}} · {{Simd}}</span><span>{{status}}</span></div></section></header>
        <main><article><h2>Durchsatz</h2>
        <div class="bar head"><strong>Variante</strong><strong>Höher ist besser</strong><b>Echtzeit</b><span>vs. Rust</span></div>
        {{bars}}
        <p>Der Echtzeitfaktor zeigt, wie viele Sekunden Audio eine Sekunde Rechenzeit verarbeitet. Rust ist die Referenz mit 1,00× in der rechten Spalte.</p>
        <p><b>Vergleich bei 320 ms</b> · Rust und die regulären C#-Läufe verwenden denselben Mindestabstand für Satzkorrekturen und den vollständigen Abschluss. Die tatsächliche Häufigkeit hängt von Pausen und Rechenzeit ab.</p>
        <p><b>Fast</b> · Separates Profil mit 3,2 s Korrekturabstand und schnellem Abschluss aus dem laufenden Stream. Die letzten Wörter können abweichen. CUDA beschleunigt große INT4-Projektionen. Die übrigen Schritte laufen auf der CPU.</p>
        </article><article><h2>Genauigkeit und Latenz</h2><div class="scroll"><table>
        <thead><tr><th>Variante</th><th>Zeit gesamt</th><th>Wortfehlerrate</th><th>Finish<br>Median</th><th>Finish<br>Max.</th><th>Push<br>P95</th><th>Push<br>Max.</th><th>Updates</th><th>CUDA-<br>Projektionen</th></tr></thead>
        <tbody>{{table}}</tbody></table></div>
        <p>Finish und Push in ms. Push P95 ist der Median der 95. Perzentile je Aufnahme. Die Wortfehlerrate zählt Ersetzungen, Auslassungen und zusätzliche Wörter relativ zur Referenz. Kleinere Werte sind besser.</p>
        <p>Alle Messungen enthalten Silero, Spracherkennung, Korrekturen und Abschluss. Modellstart, Dateizugriffe und Aufwärmen liegen außerhalb der Messung. Die Wiedergabe erfolgt ohne Echtzeitpausen.</p></article>
        <article><h2>Transkripte vergleichen</h2>{{details}}</article>
        <footer>{{E(Platform)}} · {{E(Runtime)}} · {{LogicalProcessors}} logische Prozessoren · Ein CPU-Thread pro Modell<br>
        <a href="Benchmark.json">JSON</a> · <a href="Measurements.tsv">TSV</a> ·
        <a href="https://github.com/48design/TinyASR.NET">TinyASR.NET</a> ·
        <a href="https://github.com/dkaraush/tinyasr">TinyASR von dkaraush</a> · <a href="https://www.48design.de/">48DESIGN GmbH</a></footer>
        </main></body></html>
        """;
    }
}
