using System.Globalization;
using System.Text;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

string path = args.Length > 0 ? args[0] : "spiralka.csv";
double[][] X = LoadCsv(path);
Console.WriteLine($"Muestras cargadas: {X.Length}, atributos: {X[0].Length}\n");

var rnd = new Random(123); 


var r1 = KMeans(X, m: 3, iters: 10, d: Euclidean, report: new[] { 4, 10 }, rnd);
foreach (var s in r1)
{
    PrintKMeans("1. K-means euclídea, k=3", X, s);
    SaveSvg($"ej1_iter{s.Iter}.svg", X, s, $"K-means euclidean k=3 - iteration {s.Iter}");
}


var r2 = KMeans(X, m: 4, iters: 10, d: OnlyX1, report: new[] { 4, 10 }, rnd);
foreach (var s in r2)
{
    PrintKMeans("2. K-means solo x1, k=4", X, s);
    SaveSvg($"ej2_iter{s.Iter}.svg", X, s, $"K-means only x1 k=4 - iteration {s.Iter}");
}


var r3 = Fcm(X, m: 3, iters: 20, fcmM: 2.0, report: new[] { 4, 20 }, rnd);
foreach (var s in r3)
{
    PrintFcm("3. FCM k=3, fcm_m=2", X, s, threshold: 0.6);
    SaveSvg($"ej3_iter{s.Iter}.svg", X, s, $"FCM k=3 - iteration {s.Iter} (color = most presence)");
}


static double[][] LoadCsv(string file) =>
    File.ReadAllLines(file)
        .Where(l => !string.IsNullOrWhiteSpace(l))
        .Select(l => l.Split(',')
                      .Select(v => double.Parse(v.Trim(), CultureInfo.InvariantCulture))
                      .ToArray())
        .ToArray();

// ----- Medidas de distancia -----
static double Euclidean(double[] a, double[] b)
{
    double sum = 0;
    for (int i = 0; i < a.Length; i++) { double t = a[i] - b[i]; sum += t * t; }
    return Math.Sqrt(sum);
}

static double OnlyX1(double[] a, double[] b) => Math.Abs(a[0] - b[0]);

// ----- K-means -----
static List<Snapshot> KMeans(double[][] X, int m, int iters, Func<double[], double[], double> d,
                             int[] report, Random rnd)
{
    int M = X.Length, n = X[0].Length;

    int[] idx = Enumerable.Range(0, M).OrderBy(_ => rnd.Next()).Take(m).ToArray();
    double[][] V = idx.Select(i => (double[])X[i].Clone()).ToArray();

    int[] u = new int[M];
    var snaps = new List<Snapshot>();

    for (int it = 1; it <= iters; it++)
    {
        
        for (int s = 0; s < M; s++)
        {
            int best = 0;
            double bestD = d(X[s], V[0]);
            for (int j = 1; j < m; j++)
            {
                double dj = d(X[s], V[j]);
                if (dj < bestD) { bestD = dj; best = j; }
            }
            u[s] = best;
        }

        for (int j = 0; j < m; j++)
        {
            var members = Enumerable.Range(0, M).Where(s => u[s] == j).ToList();
            if (members.Count == 0) continue;               
            for (int i = 0; i < n; i++)
                V[j][i] = members.Average(s => X[s][i]);
        }

        if (report.Contains(it))
            snaps.Add(new Snapshot(it, V.Select(v => (double[])v.Clone()).ToArray(),
                                   (int[])u.Clone(), Array.Empty<double[]>()));
    }
    return snaps;
}

// ----- Fuzzy c-means -----
static List<Snapshot> Fcm(double[][] X, int m, int iters, double fcmM, int[] report, Random rnd)
{
    int M = X.Length, n = X[0].Length;
    double[,] D = new double[m, M];
    double[,] U = new double[m, M];
    double[][] V = new double[m][];
    for (int j = 0; j < m; j++) V[j] = new double[n];

    double p = 1.0 / (1.0 - fcmM);   // exponente 1/(1-m); con m=2 vale -1

    void UpdateU()
    {
        for (int s = 0; s < M; s++)
        {
            double den = 0;
            for (int l = 0; l < m; l++) den += Math.Pow(D[l, s], p);
            for (int j = 0; j < m; j++) U[j, s] = Math.Pow(D[j, s], p) / den;
        }
    }

    void UpdateV()
    {
        for (int j = 0; j < m; j++)
            for (int i = 0; i < n; i++)
            {
                double num = 0, den = 0;
                for (int s = 0; s < M; s++)
                {
                    double w = Math.Pow(U[j, s], fcmM);
                    num += w * X[s][i];
                    den += w;
                }
                V[j][i] = num / den;
            }
    }

    for (int j = 0; j < m; j++)
        for (int s = 0; s < M; s++)
            D[j, s] = 0.1 + rnd.NextDouble();
    UpdateU();
    UpdateV();

    var snaps = new List<Snapshot>();
    for (int it = 1; it <= iters; it++)
    {
        
        for (int j = 0; j < m; j++)
            for (int s = 0; s < M; s++)
            {
                double dist = Euclidean(X[s], V[j]);
                D[j, s] = Math.Max(dist * dist, 1e-5);
            }

        UpdateU();                                          

        for (int j = 0; j < m; j++)                        
            for (int s = 0; s < M; s++)
                if (double.IsNaN(U[j, s]))
                {
                    Console.WriteLine($"Warning: NaN in U (iteration {it}). Algorithm stops.");
                    return snaps;
                }

        UpdateV();                                           // 2.5

        if (report.Contains(it))
        {
            double[][] Ucopy = Enumerable.Range(0, m)
                .Select(j => Enumerable.Range(0, M).Select(s => U[j, s]).ToArray()).ToArray();
            // etiqueta = cluster de mayor pertenencia (solo para colorear el gráfico)
            int[] labels = Enumerable.Range(0, M)
                .Select(s => Enumerable.Range(0, m).MaxBy(j => U[j, s])).ToArray();
            snaps.Add(new Snapshot(it, V.Select(v => (double[])v.Clone()).ToArray(), labels, Ucopy));
        }
    }
    return snaps;
}


static void PrintMinMax(double[][] X, List<int> members)
{
    if (members.Count == 0) { Console.WriteLine("    (vacío)"); return; }
    Console.WriteLine($"    x1: min={members.Min(k => X[k][0]):F4}  max={members.Max(k => X[k][0]):F4}");
    Console.WriteLine($"    x2: min={members.Min(k => X[k][1]):F4}  max={members.Max(k => X[k][1]):F4}");
}

static void PrintKMeans(string title, double[][] X, Snapshot s)
{
    Console.WriteLine($"=== {title} | iteration {s.Iter} ===");
    for (int j = 0; j < s.Centers.Length; j++)
    {
        var members = Enumerable.Range(0, X.Length).Where(k => s.Labels[k] == j).ToList();
        Console.WriteLine($"  Cluster {j + 1}: center=({s.Centers[j][0]:F4}, {s.Centers[j][1]:F4})  members={members.Count}");
        PrintMinMax(X, members);
    }
    Console.WriteLine();
}

static void PrintFcm(string title, double[][] X, Snapshot s, double threshold)
{
    Console.WriteLine($"=== {title} | iteration {s.Iter} (pertenence > {threshold}) ===");
    int total = 0;
    for (int j = 0; j < s.Centers.Length; j++)
    {
        var members = Enumerable.Range(0, X.Length).Where(k => s.U[j][k] > threshold).ToList();
        total += members.Count;
        Console.WriteLine($"  Cluster {j + 1}: center=({s.Centers[j][0]:F4}, {s.Centers[j][1]:F4})  members={members.Count}");
        PrintMinMax(X, members);
    }
    Console.WriteLine($"  (members without pertenence> {threshold}: {X.Length - total})\n");
}


static void SaveSvg(string file, double[][] X, Snapshot s, string title)
{
    string[] col = { "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00" };
    const int W = 600, H = 600, P = 50;

    double xMin = X.Min(p => p[0]) - 0.2, xMax = X.Max(p => p[0]) + 0.2;
    double yMin = X.Min(p => p[1]) - 0.2, yMax = X.Max(p => p[1]) + 0.2;
    double scale = Math.Min((W - 2 * P) / (xMax - xMin), (H - 2 * P) / (yMax - yMin));
    double Px(double x) => P + (x - xMin) * scale;
    double Py(double y) => H - P - (y - yMin) * scale;  

    var sb = new StringBuilder();
    sb.AppendLine($"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' style='background:white'>");
    sb.AppendLine($"<text x='{P}' y='25' font-family='sans-serif' font-size='15'>{title}</text>");

    for (int k = 0; k < X.Length; k++)
        sb.AppendLine($"<circle cx='{Px(X[k][0]):F1}' cy='{Py(X[k][1]):F1}' r='4' fill='{col[s.Labels[k] % col.Length]}' fill-opacity='0.8'/>");

    for (int j = 0; j < s.Centers.Length; j++)
        sb.AppendLine($"<rect x='{Px(s.Centers[j][0]) - 6:F1}' y='{Py(s.Centers[j][1]) - 6:F1}' width='12' height='12' " +
                      $"fill='black' stroke='{col[j % col.Length]}' stroke-width='2'/>");

    sb.AppendLine("</svg>");
    File.WriteAllText(file, sb.ToString());
}

record Snapshot(int Iter, double[][] Centers, int[] Labels, double[][] U);