#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <BinaryData.h>
using namespace juce;
using Coef = dsp::IIR::ArrayCoefficients<float>;

struct Knob { const char* id; const char* name; float lo, hi, def; int module; };
static const Knob knobs[] = {
 {"gThr","Threshold",-80,0,-45,0}, {"gRange","Range",0,40,18,0},
 {"pIn","Input",-18,18,0,1},
 {"pDrive","Drive",0,30,8,1}, {"pOut","Output",-18,18,0,1},
 {"cPeak","Peak Red.",0,100,30,2}, {"cGain","Gain",0,24,3,2},
 {"lBoost","Low Boost",0,10,0,3}, {"lCut","Low Atten",0,10,0,3},
 {"hBoost","High Boost",0,10,0,3}, {"hCut","High Atten",0,10,0,3},
 {"dThr","Threshold",-50,0,-28,4}, {"dAmt","Amount",0,100,50,4}, {"dFreq","Freq",2000,12000,6500,4},
 {"iAmt","Inflate",0,100,50,5}, {"iCurve","Curve",-50,50,0,5}, {"aMid","Mid Air",0,100,35,6}, {"aHigh","High Air",0,100,35,6}};
static const char* moduleNames[] = {"Clean Audio","Preamp 73","Compressor 2A","EQ 1A","De-Esser","Power","Fresh Air"};
static const float lowFreqs[] = {20,30,60,100}, highFreqs[] = {3000,4000,5000,8000,10000,12000,16000};

static AudioProcessorValueTreeState::ParameterLayout layout()
{
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < 7; ++i)
        l.add (std::make_unique<AudioParameterBool> (ParameterID {"on" + String (i), 1}, String (moduleNames[i]) + " On", true));
    for (auto& k : knobs)
        l.add (std::make_unique<AudioParameterFloat> (ParameterID {k.id, 1}, String (moduleNames[k.module]) + " " + k.name,
               NormalisableRange<float> (k.lo, k.hi, 0.1f), k.def));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"lFreq",1}, "Low Freq", StringArray {"20 Hz","30 Hz","60 Hz","100 Hz"}, 2));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"hFreq",1}, "High Freq", StringArray {"3k","4k","5k","8k","10k","12k","16k"}, 4));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"look",1}, "Lookahead", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"limit",1}, "Limit", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"split",1}, "Split", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"power",1}, "Plugin On", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"dyn",1}, "Air Dynamic", false));
    return l;
}

class Proc : public AudioProcessor
{
public:
    AudioProcessorValueTreeState state { *this, nullptr, "VOX", layout() };
    std::atomic<float> grGate {0}, grComp {0}, grDess {0}, preLevel {-60}, outL {-60}, outR {-60};

    std::atomic<int> order {0};   // 3 bits por posicion
    static int pack (const String& t) { int c = 0; for (int i = 0; i < 7; ++i) c |= (t[i] - '0') << (3 * i); return c; }
    void setOrder (const String& t) { state.state.setProperty ("order", t, nullptr); order = pack (t); }
    String getOrder() const { String t; for (int i = 0; i < 7; ++i) t << ((order.load() >> (3 * i)) & 7); return t; }
    Proc() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())) { order = pack ("0123465"); }
    float v (const String& id) const { return state.getRawParameterValue (id)->load(); }

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        auto o = b.getMainOutputChannelSet();
        return o == b.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }

    void prepareToPlay (double rate, int block) override
    {
        fs = rate; maxBlock = jmax (1, block); ch = jmax (1, getTotalNumInputChannels());
        dsp::ProcessSpec spec { fs, (uint32) maxBlock, (uint32) ch };
        for (auto* o : { &osPre, &osInf })
        {
            *o = std::make_unique<dsp::Oversampling<float>> ((size_t) ch, 2, dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, true);
            (*o)->initProcessing ((size_t) maxBlock);
        }
        look = roundToInt (fs * 0.003);
        delay.setMaximumDelayInSamples (look + 1); delay.prepare (spec); delay.setDelay ((float) look);
        split.prepare (spec);
        setLatencySamples (look + roundToInt (osPre->getLatencyInSamples() + osInf->getLatencyInSamples()));
        updateFilters();
        for (int c = 0; c < 2; ++c)
        {
            for (int i = 0; i < 7; ++i) { if (c == 1) f[1][i].coefficients = f[0][i].coefficients; f[c][i].reset(); }
            dcX[c] = dcY[c] = 0;
        }
        side.coefficients = new dsp::IIR::Coefficients<float> (Coef::makeBandPass (fs, 6500.0f, 1.2f)); side.reset();
        for (int i = 0; i < 7; ++i) mix[i] = v ("on" + String (i)) * v ("power");
        for (auto& a : air) for (auto& z : a) z = 0;
        airEnv = 0;
        gateEnv = compEnv = dessEnv = slow = 0; gateGain = 1; hold = 0;
    }
    void releaseResources() override {}

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        updateFilters();
        for (int start = 0; start < buf.getNumSamples(); start += maxBlock)
        {
            const int n = jmin (maxBlock, buf.getNumSamples() - start);
            AudioBuffer<float> part (buf.getArrayOfWritePointers(), ch, start, n);
            chain (part);
        }
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "VENUS ONE VOX"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock& d) override { if (auto x = state.copyState().createXml()) copyXmlToBinary (*x, d); }
    void setStateInformation (const void* d, int s) override
    {
        if (auto x = getXmlFromBinary (d, s)) { state.replaceState (ValueTree::fromXml (*x)); order = pack (state.state.getProperty ("order", "0123465").toString()); }
    }

private:
    double fs = 44100; int maxBlock = 512, ch = 2, look = 0, hold = 0;
    std::unique_ptr<dsp::Oversampling<float>> osPre, osInf;
    dsp::DelayLine<float, dsp::DelayLineInterpolationTypes::None> delay;
    dsp::LinkwitzRileyFilter<float> split;
    dsp::IIR::Filter<float> f[2][7], side;
    float air[2][2] {}, airEnv = 0, mix[7] {}, dcX[2] {}, dcY[2] {}, gateEnv = 0, gateGain = 1, compEnv = 0, slow = 0, dessEnv = 0;

    float tc (float ms) const { return std::exp (-1.0f / (0.001f * ms * (float) fs)); }

    void updateFilters()
    {
        auto g = [] (float db) { return Decibels::decibelsToGain (db); };
        const float lf = lowFreqs[(int) v ("lFreq")], hf = jmin (highFreqs[(int) v ("hFreq")], (float) fs * 0.45f);
        *f[0][0].coefficients = Coef::makeLowShelf  (fs, 110.0f, 0.7f, g (1.5f));                        // 73 iron
        *f[0][1].coefficients = Coef::makeHighShelf (fs, 12000.0f, 0.7f, g (1.0f));                      // 73 air
        *f[0][2].coefficients = Coef::makeLowShelf  (fs, lf, 0.6f, g (v ("lBoost") * 1.35f));            // Pultec boost
        *f[0][3].coefficients = Coef::makeLowShelf  (fs, jmin (lf * 4.0f, 500.0f), 0.5f, g (-v ("lCut") * 0.9f)); // Pultec atten
        *f[0][4].coefficients = Coef::makePeakFilter (fs, hf, 0.8f, g (v ("hBoost") * 1.6f));
        *f[0][5].coefficients = Coef::makeHighShelf (fs, jmin (10000.0f, (float) fs * 0.45f), 0.6f, g (-v ("hCut") * 1.6f));
        *f[0][6].coefficients = Coef::makeHighShelf (fs, 18000.0f, 0.7f, 1.0f);
        const float df = jmin (v ("dFreq"), (float) fs * 0.4f);
        if (side.coefficients != nullptr) *side.coefficients = Coef::makeBandPass (fs, df, 1.2f);
        split.setCutoffFrequency (df * 0.7f);
    }

    void chain (AudioBuffer<float>& b)
    {
        const int n = b.getNumSamples();
        float from[7], to[7];
        for (int i = 0; i < 7; ++i)
        {
            from[i] = mix[i];
            const float target = v ("on" + String (i)) * v ("power"), step = (float) n / (float) (fs * 0.02);
            to[i] = mix[i] = jlimit (mix[i] - step, mix[i] + step, target);
        }
        auto at = [&] (int m, int s) { return from[m] + (to[m] - from[m]) * (float) s / (float) n; };

        const int code = order.load();
        for (int slot = 0; slot < 7; ++slot)
        switch ((code >> (3 * slot)) & 7)
        {
        case 0:
        {
// 1. Gate / expander suave (+ lookahead)
        const float thr = v ("gThr"), range = v ("gRange"), ga = tc (1.0f), gr = tc (150.0f), er = tc (40.0f);
        const bool ahead = v ("look") > 0.5f;
        float maxGate = 0;
        for (int s = 0; s < n; ++s)
        {
            float now = 0, late = 0, d[2] {};
            for (int c = 0; c < ch; ++c)
            {
                const float x = b.getSample (c, s);
                delay.pushSample (c, x); d[c] = delay.popSample (c);
                now = jmax (now, std::abs (x)); late = jmax (late, std::abs (d[c]));
            }
            gateEnv = jmax (ahead ? now : late, gateEnv * er);
            const float level = Decibels::gainToDecibels (gateEnv, -100.0f);
            if (level >= thr) hold = (int) (fs * 0.05);
            const float cut = (level >= thr || hold > 0) ? 0.0f : jmin (range, (thr - level) * 2.0f);
            if (hold > 0) --hold;
            const float target = Decibels::decibelsToGain (-cut), a = target > gateGain ? ga : gr;
            gateGain = target + a * (gateGain - target);
            const float gain = 1.0f + at (0, s) * (gateGain - 1.0f);
            maxGate = jmax (maxGate, -Decibels::gainToDecibels (gain));
            for (int c = 0; c < ch; ++c) b.setSample (c, s, d[c] * gain);
        }
        grGate = maxGate;
        }
        break;
        case 1:
        {
const float pIn = Decibels::decibelsToGain (v ("pIn"));
        for (int c = 0; c < ch; ++c)
            for (int i = 0; i < n; ++i) b.setSample (c, i, b.getSample (c, i) * (1.0f + at (1, i) * (pIn - 1.0f)));

        // 2. Preamp estilo 1073: saturacion asimetrica a 4x
        const float drive = Decibels::decibelsToGain (v ("pDrive")), bias = 0.18f, tb = std::tanh (bias);
        const float norm = std::pow (drive, 0.35f) / (drive * (1.0f - tb * tb));
        shape (*osPre, b, from[1], to[1], [&] (float x) { return (std::tanh (drive * x + bias) - tb) * norm; });
        const float pOut = Decibels::decibelsToGain (v ("pOut"));
        for (int c = 0; c < ch; ++c)
        {
            auto* d = b.getWritePointer (c);
            for (int s = 0; s < n; ++s)
            {
                const float x = d[s], y = f[c][1].processSample (f[c][0].processSample (x));
                const float dc = y - dcX[c] + 0.9995f * dcY[c];
                dcX[c] = y; dcY[c] = dc;
                d[s] = x + at (1, s) * (dc * pOut - x);
            }
        }
        preLevel = Decibels::gainToDecibels (b.getMagnitude (0, n), -60.0f);
        }
        break;
        case 2:
        {
// 3. Compresor optico estilo LA-2A (release en dos etapas)
        const bool lim = v ("limit") > 0.5f;
        const float cThr = -v ("cPeak") * 0.45f - 3.0f, slope = lim ? 0.92f : 0.68f, knee = lim ? 4.0f : 12.0f;
        const float ca = tc (10.0f), fast = tc (60.0f), sa = tc (400.0f), sr = tc (2000.0f);
        const float makeup = Decibels::decibelsToGain (v ("cGain"));
        float maxComp = 0;
        for (int s = 0; s < n; ++s)
        {
            float peak = 0;
            for (int c = 0; c < ch; ++c) peak = jmax (peak, std::abs (b.getSample (c, s)));
            const float over = Decibels::gainToDecibels (peak, -100.0f) - cThr;
            const float want = over <= -knee / 2 ? 0.0f : over >= knee / 2 ? over * slope
                               : slope * square (over + knee / 2) / (2 * knee);
            slow = want + (want > slow ? sa : sr) * (slow - want);
            compEnv = want > compEnv ? want + ca * (compEnv - want) : jmax (slow, want + fast * (compEnv - want));
            maxComp = jmax (maxComp, compEnv * at (2, s));
            const float gain = Decibels::decibelsToGain (-compEnv) * makeup;
            for (int c = 0; c < ch; ++c) b.setSample (c, s, b.getSample (c, s) * (1.0f + at (2, s) * (gain - 1.0f)));
        }
        grComp = maxComp;
        }
        break;
        case 3:
        {
// 4. EQ estilo Pultec
        for (int c = 0; c < ch; ++c)
        {
            auto* d = b.getWritePointer (c);
            for (int s = 0; s < n; ++s)
            {
                const float x = d[s]; float y = x;
                for (int i = 2; i < 6; ++i) y = f[c][i].processSample (y);
                d[s] = x + at (3, s) * (y - x);
            }
        }
        }
        break;
        case 4:
        {
// 5. De-esser (Wide / Split)
        const bool isSplit = v ("split") > 0.5f;
        const float dThr = v ("dThr"), amt = v ("dAmt") / 100.0f, da = tc (0.5f), dr = tc (60.0f);
        float maxDess = 0;
        for (int s = 0; s < n; ++s)
        {
            float mono = 0;
            for (int c = 0; c < ch; ++c) mono += b.getSample (c, s) / (float) ch;
            const float key = std::abs (side.processSample (mono));
            dessEnv = key + (key > dessEnv ? da : dr) * (dessEnv - key);
            const float cut = jlimit (0.0f, 18.0f, (Decibels::gainToDecibels (dessEnv, -100.0f) - dThr) * amt * 1.5f);
            const float gain = Decibels::decibelsToGain (-cut);
            maxDess = jmax (maxDess, cut * at (4, s));
            for (int c = 0; c < ch; ++c)
            {
                const float x = b.getSample (c, s); float low, high;
                split.processSample (c, x, low, high);
                const float y = isSplit ? low + high * gain : x * gain;
                b.setSample (c, s, x + at (4, s) * (y - x));
            }
        }
        grDess = maxDess;
        }
        break;
        case 5:
        {
// 6. Power: curva estilo Inflator
        const float k = v ("iCurve"), A = 1.0f + (k + 50) / 100, B = -k / 50, C = (k - 50) / 100,
                    D = 0.0625f - k / 400 + k * k / 40000, wet = v ("iAmt") / 100;
        shape (*osInf, b, from[5], to[5], [&] (float x)
        {
            const float in = jlimit (-1.0f, 1.0f, x), a = std::abs (in), a2 = a * a, a3 = a2 * a;
            const float y = A * a + B * a2 + C * a3 - D * (a2 - 2 * a3 + a2 * a2);
            return x + wet * (std::copysign (y, in) - x);
        });
        }
        break;
        case 6:
        {
            const bool dyn = v ("dyn") > 0.5f;
            const float mid = v ("aMid") / 100, high = v ("aHigh") / 100, envC = tc (30.0f);
            const float k1 = 1 - std::exp (-MathConstants<float>::twoPi * 3000.0f / (float) fs);
            const float k2 = 1 - std::exp (-MathConstants<float>::twoPi * jmin (9000.0f, (float) fs * 0.4f) / (float) fs);
            for (int s = 0; s < n; ++s)
            {
                float peak = 0, add[2] {};
                for (int c = 0; c < ch; ++c)
                {
                    const float x = b.getSample (c, s);
                    air[c][0] += k1 * (x - air[c][0]); air[c][1] += k2 * (x - air[c][1]);
                    const float m = x - air[c][0], h = x - air[c][1];
                    add[c] = mid * (0.6f * m + 0.25f * std::tanh (3 * m) * std::abs (m)) + high * (1.2f * h + 0.5f * h * std::abs (h));
                    peak = jmax (peak, std::abs (h));
                }
                airEnv = peak + envC * (airEnv - peak);
                const float g = dyn ? jlimit (0.5f, 2.2f, 0.08f / (airEnv + 0.025f)) : 1.0f;
                for (int c = 0; c < ch; ++c) b.setSample (c, s, b.getSample (c, s) + at (6, s) * g * add[c]);
            }
        }
        break;
        }

        outL = Decibels::gainToDecibels (b.getMagnitude (0, 0, n), -60.0f);
        outR = Decibels::gainToDecibels (b.getMagnitude (ch - 1, 0, n), -60.0f);
    }

    template <typename Fn>
    void shape (dsp::Oversampling<float>& os, AudioBuffer<float>& b, float from, float to, Fn fn)
    {
        dsp::AudioBlock<float> block (b);
        auto up = os.processSamplesUp (block);
        const auto len = up.getNumSamples();
        for (size_t c = 0; c < up.getNumChannels(); ++c)
        {
            auto* d = up.getChannelPointer (c);
            for (size_t s = 0; s < len; ++s)
                d[s] += (from + (to - from) * (float) s / (float) len) * (fn (d[s]) - d[s]);
        }
        os.processSamplesDown (block);
    }
};

struct Look : LookAndFeel_V4
{
    Look() { setColour (ComboBox::backgroundColourId, Colour (0xff0b1830)); setColour (ComboBox::outlineColourId, Colour (0xff2a5a8c)); }
    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override
    {
        auto r = Rectangle<int> (x, y, w, h).toFloat().reduced (4);
        const auto c = r.getCentre();
        const float R = r.getWidth() / 2, cap = R * 0.76f, ang = a0 + pos * (a1 - a0);
        g.setColour (Colour (0xff0a0f1c)); g.fillEllipse (r);
        Path arc; arc.addCentredArc (c.x, c.y, R, R, 0, a0, ang, true);
        g.setColour (Colour (0xff25b8ff)); g.strokePath (arc, PathStrokeType (3.5f));
        g.setGradientFill (ColourGradient (Colour (0xfff2f4f6), c.x - cap, c.y - cap, Colour (0xff555c66), c.x + cap, c.y + cap, false));
        g.fillEllipse (Rectangle<float> (cap * 2, cap * 2).withCentre (c));
        g.setColour (Colour (0xff1fa8f0));
        g.drawLine ({ c.getPointOnCircumference (cap * 0.35f, ang), c.getPointOnCircumference (cap * 0.95f, ang) }, 3.5f);
    }
};

// Coordenadas de la imagen (1672 x 941)
static const int slotL[] = {27,286,531,754,990,1227,1465}, slotW[] = {259,245,223,236,237,233,182}; // por modulo: 0..4, Fresh Air, Power
static int leftOf (int m)  { return m == 6 ? 1227 : m == 5 ? 1460 : slotL[m]; }
static int widthOf (int m) { return m == 6 ? 233 : m == 5 ? 187 : slotW[m]; }
static const int top = 246, tall = 452;

static void box (Graphics& g, Rectangle<int> r, const String& s, uint32 back, uint32 fg = 0xffffffff)
{
    if (back != 0) { g.setColour (Colour (back)); g.fillRoundedRectangle (r.toFloat(), r.getHeight() * 0.5f); }
    g.setColour (Colour (fg)); g.setFont (FontOptions (19.0f, Font::bold)); g.drawText (s, r, Justification::centred);
}
static void segment (Graphics& g, Rectangle<int> r, const String& a, const String& b, bool second, uint32 col)
{
    box (g, r, {}, 0xff0b1528);
    box (g, r.withWidth (r.getWidth() / 2).translated (second ? r.getWidth() / 2 : 0, 0).reduced (3), {}, col);
    box (g, r.withWidth (r.getWidth() / 2), a, 0);
    box (g, r.withTrimmedLeft (r.getWidth() / 2), b, 0);
}
static void vu (Graphics& g, Rectangle<float> r, float value, float lo, float hi, const String& unit)
{
    g.setColour (Colour (0xfff8dcaa)); g.fillRoundedRectangle (r, 4);
    const Point<float> c (r.getCentreX(), r.getBottom() + 22);
    for (int i = 0; i <= 10; ++i)
    {
        g.setColour (i > 7 ? Colours::darkred : Colours::black);
        g.drawLine ({ c.getPointOnCircumference (95, -0.8f + i * 0.16f), c.getPointOnCircumference (108, -0.8f + i * 0.16f) }, 2);
    }
    g.setColour (Colours::black); g.setFont (FontOptions (13.0f, Font::bold));
    for (int i = 0; i <= 10; i += 2)
    {
        const auto t = c.getPointOnCircumference (82, -0.8f + i * 0.16f);
        g.drawText (String (roundToInt (lo + (hi - lo) * i / 10)), Rectangle<float> (30, 16).withCentre (t), Justification::centred);
    }
    g.drawText (unit, r.withTrimmedTop (r.getHeight() - 24), Justification::centred);
    const float a = -0.8f + 1.6f * jlimit (0.0f, 1.0f, value);
    g.drawLine ({ c.getPointOnCircumference (26, a), c.getPointOnCircumference (108, a) }, 2.5f);
}

class Strip : public Component
{
public:
    Strip (Proc& pr, Image& im, int module) : p (pr), skin (im), m (module)
    {
        const int px[] = { 68, 315, 560, 785, 1021, 1490, 1261 };
        setSize (widthOf (m), tall);
        click ("on" + String (m), { px[m] - 20, 256, 40, 40 });
        switch (m)
        {
            case 0: knob ("gThr", 212, 444, 78); knob ("gRange", 212, 568, 76);
                    slider ("gThr", { 92, 345, 40, 277 }, Slider::LinearVertical, true); click ("look", { 186, 646, 52, 28 }); break;
            case 1: knob ("pIn", 329, 513, 62); knob ("pDrive", 407, 492, 98); knob ("pOut", 489, 513, 62); break;
            case 2: knob ("cPeak", 595, 488, 74); knob ("cGain", 696, 488, 74); click ("limit", { 558, 622, 174, 40 }); break;
            case 3: knob ("lBoost", 820, 363, 76); knob ("hBoost", 926, 363, 76); knob ("lCut", 820, 500, 76); knob ("hCut", 927, 500, 76);
                    combo ("lFreq", { 778, 612, 90, 32 }); combo ("hFreq", { 882, 612, 90, 32 }); break;
            case 4: knob ("dThr", 1056, 494, 72); knob ("dAmt", 1167, 494, 72);
                    slider ("dFreq", { 1040, 320, 166, 120 }, Slider::LinearHorizontal, true); click ("split", { 1024, 625, 176, 42 }); break;
            case 5: knob ("iAmt", 1569, 580, 72); slider ("iCurve", { 1522, 678, 96, 12 }, Slider::LinearHorizontal, false); break;
            default: knob ("aMid", 1345, 489, 112); slider ("aHigh", { 1262, 666, 166, 20 }, Slider::LinearHorizontal, false);
                    click ("dyn", { 1253, 617, 184, 42 }); break;
        }
    }

    void paint (Graphics& g) override
    {
        const int L = leftOf (m);
        g.drawImage (skin, 0, 0, getWidth(), tall, L, top, getWidth(), tall);
        g.addTransform (AffineTransform::translation ((float) -L, (float) -top));
        auto num = [this] (const char* id) { return String (p.v (id), 1); };
        auto pct = [this] (const char* id) { return String (roundToInt (p.v (id))) + "%"; };
        if (m == 0)
        {
            box (g, { 170, 484, 86, 28 }, num ("gThr") + " dB", 0xff0b1426);
            box (g, { 170, 606, 86, 28 }, num ("gRange") + " dB", 0xff0b1426);
            g.setColour (Colour (0xff08101f)); g.fillRect (94, 340, 36, 284);
            const float y = 612 - (p.v ("gThr") + 80) / 80 * 255;
            g.setColour (Colour (0xff25c8ff)); g.fillRoundedRectangle (104, y, 16, 622 - y, 7);
            g.setColour (Colour (0xffd5dae0)); g.fillRoundedRectangle (96, y - 12, 32, 24, 5);
            const bool on = p.v ("look") > 0.5f;
            box (g, { 186, 646, 52, 28 }, {}, on ? 0xff25b8ff : 0xff39414e);
            g.setColour (Colours::white); g.fillEllipse (on ? 214.0f : 188.0f, 649, 22, 22);
        }
        else if (m == 1)
        {
            vu (g, { 315, 312, 190, 100 }, (p.preLevel + 40) / 40, -40, 0, "OUT dB");
            box (g, { 300, 580, 58, 22 }, num ("pIn"), 0); box (g, { 370, 584, 74, 22 }, num ("pDrive"), 0); box (g, { 460, 580, 58, 22 }, num ("pOut"), 0);
            box (g, { 300, 552, 58, 24 }, "IN", 0); box (g, { 370, 556, 74, 24 }, "DRIVE", 0); box (g, { 460, 552, 58, 24 }, "OUT", 0);
        }
        else if (m == 2)
        {
            vu (g, { 556, 312, 175, 100 }, 1 - p.grComp / 20, 20, 0, "GR dB");
            box (g, { 545, 538, 104, 22 }, "Peak Red.", 0, 0xff101010); box (g, { 545, 562, 104, 22 }, String (roundToInt (p.v ("cPeak"))), 0, 0xff101010);
            box (g, { 652, 538, 90, 22 }, "Gain", 0, 0xff101010); box (g, { 652, 562, 90, 22 }, num ("cGain"), 0, 0xff101010);
            segment (g, { 558, 622, 174, 40 }, "Limit", "Comp", p.v ("limit") < 0.5f, 0xffd89018);
        }
        else if (m == 3)
        {
            const char* n[] = { "Low", "High", "Low Cut", "High Cut" };
            for (int i = 0; i < 4; ++i) box (g, { i % 2 ? 877 : 772, i < 2 ? 410 : 546, 100, 26 }, n[i], 0);
            const char* id[] = { "lBoost", "hBoost", "lCut", "hCut" };
            for (int i = 0; i < 4; ++i) box (g, { i % 2 ? 877 : 772, i < 2 ? 436 : 572, 100, 22 }, num (id[i]), 0);
        }
        else if (m == 4)
        {
            g.setColour (Colour (0xff08101f)); g.fillRect (1040, 320, 166, 98);
            const float fx = 1040 + (p.v ("dFreq") - 2000) / 10000 * 166, dip = 326 + p.grDess * 4.5f;
            Path c; c.startNewSubPath (1040, 326); c.quadraticTo (fx - 12, 326, fx, dip); c.quadraticTo (fx + 12, 326, 1206, 326);
            g.setColour (Colour (0xff25c8ff)); g.strokePath (c, PathStrokeType (2.5f)); g.fillEllipse (fx - 6, dip - 6, 12, 12);
            box (g, { 1118, 394, 88, 22 }, String (roundToInt (p.v ("dFreq"))) + " Hz", 0);
            box (g, { 1040, 394, 76, 22 }, "GR " + String (p.grDess.load(), 0), 0);
            box (g, { 1012, 570, 90, 28 }, num ("dThr") + " dB", 0xff10213a); box (g, { 1124, 570, 88, 28 }, pct ("dAmt"), 0xff10213a);
            segment (g, { 1024, 625, 176, 42 }, "Wide", "Split", p.v ("split") > 0.5f, 0xff1670b0);
        }
        else if (m == 5)
        {
            g.setColour (Colour (0xff08101f)); g.fillRect (1570, 335, 18, 192);
            const float h = jlimit (0.0f, 1.0f, (p.outL + 30) / 30) * 190;
            g.setColour (Colour (0xff35d0ff)); g.fillRect (1572.0f, 526 - h, 14.0f, h);
            box (g, { 1532, 652, 76, 28 }, pct ("iAmt"), 0xff0b1426);
        }
        else
        {
            box (g, { 1302, 566, 88, 28 }, pct ("aMid"), 0xff0b1426);
            segment (g, { 1253, 617, 184, 42 }, "Natural", "Dynamic", p.v ("dyn") > 0.5f, 0xff1670b0);
            box (g, { 1270, 684, 150, 12 }, {}, 0);
        }
        if (p.v ("on" + String (m)) < 0.5f)
        {
            g.setColour (Colours::black.withAlpha (0.55f)); g.fillRect (L + 8, 300, getWidth() - 16, 392);
        }
    }
    // arrastrar la cabecera para cambiar de sitio
    void mouseDown (const MouseEvent& e) override { dragging = e.y < 55; if (dragging) toFront (false); startX = getX(); }
    void mouseDrag (const MouseEvent& e) override { if (dragging) setTopLeftPosition (startX + e.getEventRelativeTo (getParentComponent()).getDistanceFromDragStartX(), getY()); }
    void mouseUp (const MouseEvent&) override { if (dragging && onDrop) onDrop (m, getBounds().getCentreX()); }
    std::function<void (int, int)> onDrop;

private:
    void knob (const char* id, int cx, int cy, int size) { slider (id, { cx - size / 2, cy - size / 2, size, size }, Slider::RotaryHorizontalVerticalDrag, false); }
    void slider (const char* id, Rectangle<int> r, Slider::SliderStyle style, bool hidden)
    {
        auto* s = sliders.add (new Slider (style, Slider::NoTextBox));
        if (hidden) s->setAlpha (0.0f);
        s->setBounds (r.translated (-leftOf (m), -top)); addAndMakeVisible (s);
        sa.add (new AudioProcessorValueTreeState::SliderAttachment (p.state, id, *s));
    }
    void click (const String& id, Rectangle<int> r)
    {
        auto* b = buttons.add (new TextButton());
        b->setAlpha (0.0f); b->setBounds (r.translated (-leftOf (m), -top)); addAndMakeVisible (b);
        b->onClick = [this, id] { auto* q = p.state.getParameter (id); q->setValueNotifyingHost (q->getValue() > 0.5f ? 0.0f : 1.0f); };
    }
    void combo (const String& id, Rectangle<int> r)
    {
        auto* c = combos.add (new ComboBox());
        c->addItemList (static_cast<AudioParameterChoice*> (p.state.getParameter (id))->choices, 1);
        c->setBounds (r.translated (-leftOf (m), -top)); addAndMakeVisible (c);
        ca.add (new AudioProcessorValueTreeState::ComboBoxAttachment (p.state, id, *c));
    }
    Proc& p; Image& skin; const int m; int startX = 0; bool dragging = false;
    OwnedArray<Slider> sliders; OwnedArray<TextButton> buttons; OwnedArray<ComboBox> combos;
    OwnedArray<AudioProcessorValueTreeState::SliderAttachment> sa;
    OwnedArray<AudioProcessorValueTreeState::ComboBoxAttachment> ca;
};

class Panel : public Component, private Timer
{
public:
    explicit Panel (Proc& pr) : p (pr), skin (ImageCache::getFromMemory (BinaryData::skin_png, BinaryData::skin_pngSize))
    {
        setLookAndFeel (&lnf);
        setSize (1672, 941);
        for (int m = 0; m < 7; ++m)
        {
            auto* s = strips.add (new Strip (p, skin, m));
            s->onDrop = [this] (int module, int centre)
            {
                if (solo >= 0) { place(); return; }
                auto order = p.getOrder().removeCharacters (String (module));
                int x = 27, at = 0;
                for (int i = 0; i < order.length(); ++i)
                {
                    const int w = widthOf (order[i] - '0');
                    if (centre > x + w / 2) at = i + 1;
                    x += w;
                }
                p.setOrder (order.substring (0, at) + String (module) + order.substring (at));
                place();
            };
            addAndMakeVisible (s);
        }
        place();
        startTimerHz (30);
    }
    ~Panel() override { setLookAndFeel (nullptr); }

    void paint (Graphics& g) override
    {
        g.setImageResamplingQuality (Graphics::highResamplingQuality);
        g.drawImageAt (skin, 0, 0);
        g.setGradientFill (ColourGradient (Colour (0xffffc24a).withAlpha (0.85f * glow), 858, 80,
                                           Colours::transparentBlack, 858 + 90 + 230 * glow, 80, true));
        g.fillEllipse (538, -240, 640, 640);
        {   // redibuja solo la silueta del bulbo, sin recuadro
            Graphics::ScopedSaveState save (g);
            Path bulb; bulb.addEllipse (826, 27, 64, 80); bulb.addRoundedRectangle (841, 96, 34, 44, 6);
            g.reduceClipRegion (bulb); g.setOpacity (0.7f); g.drawImageAt (skin, 0, 0);
        }
        g.setColour (Colours::black.withAlpha (0.45f * (1 - glow))); g.fillEllipse (826, 27, 64, 80);
        segment (g, { 562, 52, 184, 62 }, "ON", "OFF", p.v ("power") < 0.5f, 0xff22b8f0);
        const auto order = p.getOrder();
        if (solo >= 0)
        {
            g.setColour (Colour (0xff050d22)); g.fillRoundedRectangle (22, 240, 1630, 462, 14);
        }
        if (order != "0123465")   // pestanas en el nuevo orden
            for (int i = 0; i < 7; ++i)
                box (g, { 40 + i * 229, 168, 222, 58 }, moduleNames[order[i] - '0'], 0xff0c1c3a);
        for (int i = 0; i < 7; ++i)
            if (order[i] - '0' == solo)
            {
                g.setColour (Colour (0xff4fe0ff)); g.drawRoundedRectangle (tab (i).toFloat(), 18, 4);
            }
        led (g, 737, shownL); led (g, 828, shownR);
    }
    void mouseUp (const MouseEvent& e) override
    {
        for (int i = 0; i < 7; ++i)
            if (tab (i).contains (e.getPosition()))
            {
                const int m = p.getOrder()[i] - '0';
                solo = solo == m ? -1 : m;   // otro clic: vuelven todos
                place(); repaint();
                return;
            }
        if (Rectangle<int> (562, 52, 184, 62).contains (e.getPosition()))
            p.state.getParameter ("power")->setValueNotifyingHost (e.x < 654 ? 1.0f : 0.0f);
    }

private:
    int solo = -1;
    Rectangle<int> tab (int i) const
    {
        static const int x[] = { 40, 318, 534, 752, 950, 1167, 1422, 1642 };
        if (p.getOrder() != "0123465") return { 40 + i * 229, 168, 222, 58 };
        return { x[i], 165, x[i + 1] - x[i] - 4, 66 };
    }
    void place()
    {
        const auto order = p.getOrder();
        int x = 27;
        for (int i = 0; i < 7; ++i)
        {
            const int m = order[i] - '0';
            strips[m]->setVisible (solo < 0 || solo == m);
            strips[m]->setTopLeftPosition (solo == m ? 836 - widthOf (m) / 2 : x, top); x += widthOf (m);
        }
    }
    static void led (Graphics& g, int y, float level)
    {
        static const float px[] = {120,250,383,502,618,731,842,947,1039,1121,1204,1282,1362,1478,1604};
        static const float db[] = {-48,-36,-30,-24,-15,-12,-9,-6,-4,-3,-2,-1,0,3,6};
        g.setColour (Colour (0xff070d1a)); g.fillRect (112, y - 2, 1494, 50);
        for (int x = 114, i = 1; x < 1600; x += 18)
        {
            while (i < 14 && (float) x > px[i]) ++i;
            const float d = jmap ((float) x, px[i-1], px[i], db[i-1], db[i]);
            const Colour c (d < -18 ? 0xff45e03a : d < -6 ? 0xffffd12e : d < 0 ? 0xffff7a1c : 0xffff2a2a);
            g.setColour (level >= d ? c : c.withAlpha (0.16f)); g.fillRect (x, y, 13, 46);
        }
    }
    void timerCallback() override
    {
        shownL = jmax (p.outL.load(), shownL - 1.2f);
        shownR = jmax (p.outR.load(), shownR - 1.2f);
        float sum = 0; int i = 1;
        for (auto* q : p.getParameters()) sum += q->getValue() * (float) i++;
        if (std::abs (sum - last) > 0.0001f && last >= 0) flash = 1.0f;   // destello al mover un control
        last = sum; flash *= 0.93f;
        const float work = (p.grGate / 30 + p.grComp / 8 + p.grDess / 8)
                         + p.v ("pDrive") / 30 + (p.v ("aMid") + p.v ("aHigh")) / 250 + p.v ("iAmt") / 200
                         + (p.v ("lBoost") + p.v ("hBoost")) / 15;
        const float audio = jlimit (0.0f, 1.0f, (shownL + 36) / 36);
        const float target = p.v ("power") < 0.5f ? 0.0f : jmin (1.0f, jmax (flash, 0.15f + 0.4f * jmin (1.0f, work) + 0.55f * audio));
        glow += 0.5f * (target - glow);
        if (p.getOrder() != shownOrder) { shownOrder = p.getOrder(); place(); }
        repaint();
    }

    Proc& p; Image skin; Look lnf; float glow = 0, flash = 0, last = -1, shownL = -60, shownR = -60;
    String shownOrder; OwnedArray<Strip> strips;
};

class Editor : public AudioProcessorEditor
{
public:
    explicit Editor (Proc& p) : AudioProcessorEditor (p), panel (p)
    {
        addAndMakeVisible (panel);
        setResizable (true, true);
        getConstrainer()->setFixedAspectRatio (1672.0 / 941.0);
        setResizeLimits (1003, 564, 1672, 941);
        setSize (1504, 846);
    }
    void resized() override { panel.setTransform (AffineTransform::scale ((float) getWidth() / 1672.0f)); }
private:
    Panel panel;
};

AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
