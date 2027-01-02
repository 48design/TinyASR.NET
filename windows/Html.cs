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
        var timing = new StringBuilder();
        var gpuStats = new StringBuilder();
        var kernels = new StringBuilder();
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
                <tr class="{Color(m)}"><td><em></em>{E(m.Engine)}</td><td>{N(m.SecondsPerRound)} s</td>
                <td>{N(m.CpuRatio)}×</td><td>{N(m.Wer)} % <small>({m.Errors}/{m.Words})</small></td>
                <td>{m.ChangedTranscripts}/{Rounds*Clips}</td><td>{m.WordEditsFromCpu}</td>
                <td>{N(m.MedianClipMs,1)}</td><td>{N(m.P95ClipMs,1)}</td><td>{N(m.MaxClipMs,1)}</td></tr>
                """);
            if (!Offline)
                timing.Append($"""
                    <tr><td>{E(m.Engine)}</td><td>{N(m.MedianFinishMs,1)}</td><td>{N(m.P95FinishMs,1)}</td>
                    <td>{N(m.MaxFinishMs,1)}</td><td>{N(m.MedianPushP95Ms,1)}</td><td>{N(m.MaxPushMs,1)}</td><td>{m.Partials}</td></tr>
                    """);
            if (m.Device is not { } d) continue;
            gpuStats.Append($"""
                <tr><td>{E(m.Engine)}</td><td>{m.AcceleratedClips}/{Rounds*Clips}</td>
                <td>{N(m.CudaProjections,0)}</td><td>{N(m.CudaBlocks,0)}</td>
                <td>{N(d.UploadCalls,0)} / {N(d.DownloadCalls,0)}</td>
                <td>{N(d.UploadBytes/1048576d,1)} / {N(d.DownloadBytes/1048576d,1)}</td>
                <td>{N(d.KernelLaunches/m.Seconds,0)}</td><td>{N(d.PeakResidentBytes/1048576d,1)}</td></tr>
                """);
            if (Profiling)
                kernels.Append($"""
                    <tr><td>{E(m.Engine)}</td><td>{N(d.UploadMs)}</td><td>{N(d.QuantizeMs)}</td>
                    <td>{N(d.MultiplyMs)}</td><td>{N(d.DownloadMs)}</td>
                    <td>{N(d.HostWaitMs)}</td><td>{N(d.InferenceMs)}</td></tr>
                    """);
        }
        foreach (var clip in Rows.GroupBy(r => (r.Round, r.Clip)))
        {
            var first = clip.First();
            details.Append($"<details><summary>{E(first.Clip)} <small> &nbsp; {N(first.Samples / 16000d)} s · Lauf {first.Round}</small></summary>");
            details.Append($"<div class='trans'><b>Referenz</b><span>{E(first.Reference)}</span></div>");
            foreach (var r in clip.OrderBy(r => Summaries.FindIndex(s => s.Engine == r.Engine)))
            {
                string baseline = r.Engine.EndsWith(" Fast", StringComparison.Ordinal) ? "C# CPU Fast" : "C# CPU";
                bool changed = clip.First(x => x.Engine == baseline).Timing.Text != r.Timing.Text;
                details.Append($"<div class='trans{(changed ? " changed" : "")}'><b>{E(r.Engine)}<small>{N(r.Timing.TotalUs / 1e6)} s · {r.Errors} Fehler</small></b><span>{E(r.Timing.Text)}</span></div>");
            }
            details.Append("</details>");
        }
        string status = CudaError == null ? $"CUDA · {E(Gpu)} · {ProjectionValuesChecked} Projektionswerte und {BlockValuesChecked} Blockwerte geprüft" : $"CUDA ohne Wert · {E(Gpu)} {E(CudaError)}";
        string title = Offline ? $"Offline · {Threads} CPU-Thread(s)" : "Live-Benchmark";
        string root = Offline ? "../" : "";
        string links = AllSuites ? $"""
            <p class="links"><a href="{root}Benchmark.html">Live</a> ·
            <a href="{root}Offline-1/Benchmark.html">Offline 1</a> · <a href="{root}Offline-4/Benchmark.html">Offline 4</a></p>
            """ : "";
        string rejected = string.Concat(Rejected.Select(r => $"<p><b>{E(r.Key)} verworfen</b> · {E(r.Value)}</p>"));
        string liveText = Offline ? "" : """
            <p>Rust und die regulären C#-Läufe verwenden 320 ms Mindestabstand für Satzkorrekturen und den vollständigen Abschluss. Die tatsächliche Häufigkeit hängt von Pausen und Rechenzeit ab.</p>
            <p><b>Fast</b> · Separates Profil mit 3,2 s Korrekturabstand und schnellem Abschluss. Die letzten Wörter können abweichen.</p>
            """;
        string liveTiming = Offline ? "" : $"""
            <article><h2>Live-Latenzen in ms</h2><div class="scroll"><table>
            <thead><tr><th>Variante</th><th>Finish Median</th><th>Finish P95</th><th>Finish Max.</th><th>Push P95</th><th>Push Max.</th><th>Updates</th></tr></thead>
            <tbody>{timing}</tbody></table></div><p>Push P95 ist der Median der 95. Perzentile je Aufnahme.</p></article>
            """;
        var pairs = new StringBuilder();
        foreach (var m in Summaries.Where(x => x.Engine is "C# CUDA" or "C# CUDA Fast"))
        {
            var before = Summaries.Find(x => x.Engine == m.Engine.Replace("CUDA", "CUDA Proj"));
            if (before?.Device is not { } prev || m.Device is not { } curr) continue;
            var bytes = (double)(prev.UploadBytes + prev.DownloadBytes);
            var change = 100 * ((curr.UploadBytes + curr.DownloadBytes) / bytes - 1);
            pairs.Append($"""
                <tr><td>{E(m.Engine)}</td><td>{N(before.SecondsPerRound)} s</td><td>{N(m.SecondsPerRound)} s</td>
                <td>{N(before.Seconds / m.Seconds)}×</td><td>{N(change,1)} %</td><td>{N(m.Wer-before.Wer)}</td></tr>
                """);
        }
        string abTable = pairs.Length == 0 ? "" : $"""
            <article><h2>Einzelne Projektionen oder ganze Blöcke</h2><div class="scroll"><table>
            <thead><tr><th>Variante</th><th>Proj / Lauf</th><th>Blöcke / Lauf</th><th>Durchsatz vs. Proj</th><th>Δ Transferbytes</th><th>Δ WER (Pp.)</th></tr></thead>
            <tbody>{pairs}</tbody></table></div>
            <p>Vergleich der erzwungenen CUDA-Pfade im selben Build. Werte über 1× bedeuten mehr Durchsatz mit Blöcken. Negative Differenzen bedeuten weniger Transferbytes bzw. eine niedrigere Wortfehlerrate.</p></article>
            """;
        string gpuTable = gpuStats.Length == 0 ? "" : $"""
            <article><h2>CUDA-Arbeit und Datentransfers</h2><div class="scroll"><table>
            <thead><tr><th>Variante</th><th>Clips mit GPU</th><th>Projektionen</th><th>Blöcke</th><th>Upload / Download</th><th>↑ / ↓ MiB</th><th>Starts/s</th><th>Puffer MiB</th></tr></thead>
            <tbody>{gpuStats}</tbody></table></div>
            <p>CUDA nutzt zusammenhängende Feed-Forward-Blöcke. Proj überträgt jede Projektion einzeln. Auto entscheidet je nach Arbeitslast und kann vollständig auf der CPU bleiben.</p>
            <p>Jeder bestätigte Block zählt zwei Projektionen. Aktivierungstransfers und Kernelstarts enthalten auch Kalibrierung und Prüfung. Puffer MiB zeigt die gemeinsame Spitzengröße der Geräte-Puffer aller geladenen Modelle ohne CUDA-Kontext.</p></article>
            """;
        string diagnostic = kernels.Length == 0 ? "" : $"""
            <article><h2>CUDA-Profil · Summen in ms</h2><div class="scroll"><table>
            <thead><tr><th>Variante</th><th>Upload</th><th>Quantisierung</th><th>Matrixprodukt</th><th>Download</th><th>Host wartet</th><th>Gerätepfad</th></tr></thead>
            <tbody>{kernels}</tbody></table></div><p>Die Wartezeit überschneidet sich mit der GPU-Ausführung. Zeiten nicht addieren. <a href="Shapes.tsv">Projektionen nach Matrixgröße</a></p></article>
            """;
        return $$"""
        <!doctype html>
        <html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
        <title>TinyASR.NET · {{title}}</title>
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
        .bar{display:grid;grid-template-columns:180px 1fr 86px 82px;align-items:center;gap:16px;margin:12px 0}
        .bar>div{height:20px;background:#eef2f6;border-radius:5px}
        .bar i{display:block;height:100%;border-radius:5px;background:var(--ink)}.bar b,.bar span{text-align:right}
        .bar strong{font-weight:600}.bar.head{font-size:12px;color:#516677}
        .cpu{--ink:#3474d1}.cuda{--ink:#009481}.rust{--ink:#d76635}
        .scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
        td,th{padding:10px 9px;border-bottom:1px solid #e8edf2;text-align:right}
        th{font-weight:600;color:#516677;font-size:12px}td:first-child,th:first-child{text-align:left;padding-left:0;font-weight:600}
        em{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ink);margin-right:8px}
        details{border-top:1px solid #e8edf2}summary{cursor:pointer;padding:12px 0;font-weight:600}
        .trans{display:grid;grid-template-columns:185px 1fr;gap:16px;padding:12px;background:#f5f8fa;margin-bottom:6px;border-radius:7px}
        .changed{background:#fff2dc}.links a{color:#5ce7cc}.trans small{display:block}.trans span{overflow-wrap:anywhere}
        @media(max-width:600px){
          .bar{grid-template-columns:90px 1fr 57px 49px;font-size:12px;gap:5px}
          .bar.head{font-size:10px}.trans{grid-template-columns:1fr;gap:5px}
        }
        @media print{body{background:white}header{background:white;color:#101c2a}article{break-inside:avoid}
          .bar i{print-color-adjust:exact}table{font-size:11px}td,th{padding:4px}
        }
        </style></head>
        <body><header><section><nav><b>48DESIGN</b><span>{{Started:dd.MM.yyyy · HH:mm}} Uhr</span></nav>
        <h1>TinyASR.NET · {{title}}</h1>
        <p>{{Clips}} deutsche Aufnahmen · {{N(AudioSeconds)}} s Audio pro Durchlauf · Durchläufe {{Rounds}} · Beam 4 · {{(Offline ? 1000 : 100)}}-ms-Pakete</p>
        <div><span>{{E(Cpu)}} · {{Simd}}</span><span>{{status}}</span><span>{{E(Build)}}</span></div>{{links}}</section></header>
        <main><article><h2>Durchsatz</h2>
        {{(Profiling ? "<p><b>Diagnoselauf mit zusätzlichem Messaufwand. Zeiten ohne --profile vergleichen.</b></p>" : "")}}
        {{(PackedRequested ? "<p>Experimentelle CUDA-Kernel angefordert.</p>" : "")}}
        {{rejected}}
        <div class="bar head"><strong>Variante</strong><strong>Höher ist besser</strong><b>Echtzeit</b><span>vs. Rust</span></div>
        {{bars}}
        <p>Der Echtzeitfaktor zeigt, wie viele Sekunden Audio eine Sekunde Rechenzeit verarbeitet. Rust ist die Referenz mit 1,00× in der rechten Spalte.</p>
        {{liveText}}
        </article><article><h2>Genauigkeit und Latenz</h2><div class="scroll"><table>
        <thead><tr><th>Variante</th><th>Ø Zeit/Lauf</th><th>vs. CPU</th><th>Wortfehlerrate</th><th>Text ≠ CPU</th><th>Wortdistanz</th><th>Clip Median</th><th>Clip P95</th><th>Clip Max.</th></tr></thead>
        <tbody>{{table}}</tbody></table></div>
        <p>Clip-Zeiten in ms. Die Wortfehlerrate bezieht sich auf den Referenztext. Die beiden Spalten daneben zeigen geänderte Transkripte und die gesamte Wortdistanz gegenüber der passenden CPU-Variante.</p>
        <p>Alle Messungen enthalten Silero und Spracherkennung bis zum Abschluss. Modellstart, Dateizugriffe und Aufwärmen liegen außerhalb der Messung. Die Wiedergabe erfolgt ohne Echtzeitpausen.</p></article>
        {{abTable}}{{liveTiming}}{{gpuTable}}{{diagnostic}}
        <article><h2>Transkripte vergleichen</h2><p>Abweichungen zur passenden CPU-Variante sind farbig hinterlegt.</p>{{details}}</article>
        <footer>{{E(Platform)}} · {{E(Runtime)}} · {{LogicalProcessors}} logische Prozessoren · CPU-Threads pro Modell {{Threads}}<br>
        <a href="Benchmark.json">JSON</a> · <a href="Measurements.tsv">TSV</a> ·
        <a href="https://github.com/48design/TinyASR.NET">TinyASR.NET</a> ·
        <a href="https://github.com/dkaraush/tinyasr">TinyASR von dkaraush</a> · <a href="https://www.48design.de/">48DESIGN GmbH</a></footer>
        </main></body></html>
        """;
    }
}
