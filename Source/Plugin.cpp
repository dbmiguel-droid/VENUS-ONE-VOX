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
 {"iAmt","Inflate",0,100,50,5}, {"iCurve","Curve",-50,50,0,5}};
static const char* moduleNames[] = {"Clean Audio","Preamp 73","Compressor 2A","EQ 1A","De-Esser","Power"};
static const float lowFreqs[] = {20,30,60,100}, highFreqs[] = {3000,4000,5000,8000,10000,12000,16000};

static AudioProcessorValueTreeState::ParameterLayout layout()
{
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < 6; ++i)
        l.add (std::make_unique<AudioParameterBool> (ParameterID {"on" + String (i), 1}, String (moduleNames[i]) + " On", true));
    for (auto& k : knobs)
        l.add (std::make_unique<AudioParameterFloat> (ParameterID {k.id, 1}, String (moduleNames[k.module]) + " " + k.name,
               NormalisableRange<float> (k.lo, k.hi, 0.1f), k.def));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"lFreq",1}, "Low Freq", StringArray {"20 Hz","30 Hz","60 Hz","100 Hz"}, 2));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID {"hFreq",1}, "High Freq", StringArray {"3k","4k","5k","8k","10k","12k","16k"}, 4));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"look",1}, "Lookahead", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"limit",1}, "Limit", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID {"split",1}, "Split", true));
    return l;
}

class Proc : public AudioProcessor
{
public:
    AudioProcessorValueTreeState state { *this, nullptr, "VOX", layout() };
    std::atomic<float> grGate {0}, grComp {0}, grDess {0}, preLevel {-60}, outL {-60}, outR {-60};

    Proc() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo()).withOutput ("Out", AudioChannelSet::stereo())) {}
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
        for (int i = 0; i < 6; ++i) mix[i] = v ("on" + String (i));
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
        if (auto x = getXmlFromBinary (d, s)) state.replaceState (ValueTree::fromXml (*x));
    }

private:
    double fs = 44100; int maxBlock = 512, ch = 2, look = 0, hold = 0;
    std::unique_ptr<dsp::Oversampling<float>> osPre, osInf;
    dsp::DelayLine<float, dsp::DelayLineInterpolationTypes::None> delay;
    dsp::LinkwitzRileyFilter<float> split;
    dsp::IIR::Filter<float> f[2][7], side;
    float mix[6] {}, dcX[2] {}, dcY[2] {}, gateEnv = 0, gateGain = 1, compEnv = 0, slow = 0, dessEnv = 0;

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
        float from[6], to[6];
        for (int i = 0; i < 6; ++i)
        {
            from[i] = mix[i];
            const float target = v ("on" + String (i)), step = (float) n / (float) (fs * 0.02);
            to[i] = mix[i] = jlimit (mix[i] - step, mix[i] + step, target);
        }
        auto at = [&] (int m, int s) { return from[m] + (to[m] - from[m]) * (float) s / (float) n; };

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

        // 6. Power: curva estilo Inflator
        const float k = v ("iCurve"), A = 1.0f + (k + 50) / 100, B = -k / 50, C = (k - 50) / 100,
                    D = 0.0625f - k / 400 + k * k / 40000, wet = v ("iAmt") / 100;
        shape (*osInf, b, from[5], to[5], [&] (float x)
        {
            const float in = jlimit (-1.0f, 1.0f, x), a = std::abs (in), a2 = a * a, a3 = a2 * a;
            const float y = A * a + B * a2 + C * a3 - D * (a2 - 2 * a3 + a2 * a2);
            return x + wet * (std::copysign (y, in) - x);
        });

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

// Todo se dibuja en coordenadas de la imagen (1672 x 941) y se escala
class Panel : public Component, private Timer
{
public:
    explicit Panel (Proc& pr) : p (pr), skin (ImageCache::getFromMemory (BinaryData::skin_png, BinaryData::skin_pngSize))
    {
        setLookAndFeel (&lnf);
        knob ("gThr", 236, 465, 70);  knob ("gRange", 236, 587, 66);
        knob ("pIn", 381, 535, 62);   knob ("pDrive", 463, 515, 96);  knob ("pOut", 551, 535, 62);
        knob ("cPeak", 675, 506, 80); knob ("cGain", 785, 506, 80);
        knob ("lBoost", 941, 381, 82); knob ("hBoost", 1080, 381, 82);
        knob ("lCut", 941, 520, 80);   knob ("hCut", 1082, 520, 80);
        knob ("dThr", 1247, 520, 74);  knob ("dAmt", 1375, 520, 74);
        knob ("iAmt", 1562, 593, 70);
        bar ("gThr", { 112, 345, 40, 300 }, Slider::LinearVertical);
        bar ("dFreq", { 1222, 441, 200, 22 }, Slider::LinearHorizontal);
        bar ("iCurve", { 1515, 688, 95, 16 }, Slider::LinearHorizontal);
        const int px[] = { 86, 363, 629, 885, 1199, 1479 };
        for (int i = 0; i < 6; ++i) click ("on" + String (i), { px[i] - 17, 273, 34, 34 });
        click ("look", { 210, 662, 54, 27 });
        click ("limit", { 642, 647, 90, 34 });  click ("limit", { 732, 647, 92, 34 });
        click ("split", { 1212, 648, 100, 34 }); click ("split", { 1312, 648, 100, 34 });
        combo ("lFreq", { 895, 625, 95, 32 });   combo ("hFreq", { 1036, 625, 95, 32 });
        setSize (1672, 941);
        startTimerHz (30);
    }
    ~Panel() override { setLookAndFeel (nullptr); }

    void paint (Graphics& g) override
    {
        g.drawImage (skin, getLocalBounds().toFloat());
        patch (g, { 1604, 48, 46, 40 }, 0xff070d1c);   // logo ajeno
        // bombilla
        g.setGradientFill (ColourGradient (Colour (0xffffb23c).withAlpha (0.85f * glow), 838, 85,
                                           Colours::transparentBlack, 838 + 80 + 90 * glow, 85, true));
        g.fillEllipse (668, -85, 340, 340);
        g.setColour (Colours::black.withAlpha (0.6f * (1 - glow))); g.fillEllipse (792, 20, 92, 112);

        text (g, String (p.v ("gThr"), 1) + " dB", { 192, 503, 88, 28 }, 0xff0b1426);
        text (g, String (p.v ("gRange"), 1) + " dB", { 192, 624, 88, 28 }, 0xff0b1426);
        patch (g, { 112, 340, 40, 306 }, 0xff08101f);
        const float ty = 640 - (p.v ("gThr") + 80) / 80 * 290;
        g.setColour (Colour (0xff25c8ff)); g.fillRoundedRectangle (124, ty, 16, 642 - ty, 7);
        g.setColour (Colour (0xffd5dae0)); g.fillRoundedRectangle (116, ty - 12, 32, 24, 5);
        patch (g, { 210, 662, 54, 27 }, 0xff0f2038);
        pill (g, { 212, 665, 48, 22 }, p.v ("look") > 0.5f);

        
        text (g, "IN", { 351, 572, 60, 22 }, 0); text (g, "DRIVE", { 428, 580, 70, 22 }, 0); text (g, "OUT", { 521, 572, 60, 22 }, 0);
        vu (g, { 368, 327, 200, 108 }, (p.preLevel + 40) / 40, "OUTPUT");
        vu (g, { 630, 325, 200, 108 }, 1 - p.grComp / 20, "GAIN RED.");

        
        g.setColour (Colours::black); g.setFont (FontOptions (17.0f));
        g.drawText ("Peak Red. " + String (p.v ("cPeak"), 0), 618, 565, 116, 40, Justification::centred);
        g.drawText ("Gain " + String (p.v ("cGain"), 1), 736, 565, 100, 40, Justification::centred);
                segment (g, { 640, 646, 188, 36 }, "Limit", "Compress", p.v ("limit") < 0.5f, 0xffe8a830);

        const char* eq[] = { "Low Boost", "High Boost", "Low Atten", "High Atten" };
        for (int i = 0; i < 4; ++i)
        {
            const int cx = i % 2 ? 1081 : 941, y = i < 2 ? 430 : 570;
            text (g, eq[i], { cx - 66, y, 132, 30 }, 0);
        }
        

        // de-esser: curva en vivo
        patch (g, { 1224, 330, 196, 106 }, 0xff08101f);
        const float fx = 1224 + (p.v ("dFreq") - 2000) / 10000 * 196, dip = 342 + jmin (18.0f, p.grDess.load()) * 4.5f;
        Path c; c.startNewSubPath (1224, 342); c.cubicTo (fx - 35, 342, fx - 18, dip, fx, dip); c.cubicTo (fx + 18, dip, fx + 35, 350, 1420, 350);
        g.setColour (Colour (0xff25c8ff)); g.strokePath (c, PathStrokeType (2.5f)); g.fillEllipse (fx - 8, dip - 8, 16, 16);
        text (g, "Freq " + String (p.v ("dFreq"), 0) + " Hz", { 1215, 463, 214, 20 }, 0xff0b1730);
        text (g, String (p.v ("dThr"), 1) + " dB", { 1200, 592, 96, 26 }, 0xff10213a);
        text (g, String (roundToInt (p.v ("dAmt"))) + "%", { 1330, 592, 90, 26 }, 0xff10213a);
                segment (g, { 1210, 647, 204, 36 }, "Wide", "Split", p.v ("split") > 0.5f, 0xff1670b0);

        patch (g, { 1565, 342, 22, 200 }, 0xff08101f);
        const float h = jlimit (0.0f, 1.0f, (jmax (shownL, shownR) + 30) / 30) * 196;
        g.setColour (Colour (0xff35d0ff)); g.fillRect (1567.0f, 540 - h, 18.0f, h);
        text (g, String (roundToInt (p.v ("iAmt"))) + "%", { 1522, 662, 80, 25 }, 0xff0b1426);

        led (g, 756, shownL); led (g, 839, shownR);

        const int mx[] = { 58, 340, 612, 866, 1176, 1463 }, mw[] = { 262, 252, 232, 286, 262, 160 };
        for (int i = 0; i < 6; ++i)
            if (p.v ("on" + String (i)) < 0.5f)
            {
                g.setColour (Colours::black.withAlpha (0.55f));
                g.fillRect (mx[i], 312, mw[i], 390);
                g.fillEllipse (Rectangle<float> (34, 34).withCentre ({ i == 0 ? 86.0f : i == 1 ? 363.0f : i == 2 ? 629.0f : i == 3 ? 885.0f : i == 4 ? 1199.0f : 1479.0f, 290.0f }));
            }
    }

private:
    static void patch (Graphics& g, Rectangle<int> r, uint32 col) { g.setColour (Colour (col)); g.fillRoundedRectangle (r.toFloat(), 5); }
    static void text (Graphics& g, const String& s, Rectangle<int> r, uint32 back)
    {
        if (back != 0) { g.setColour (Colour (back)); g.fillRoundedRectangle (r.toFloat(), r.getHeight() * 0.5f); }
        g.setColour (Colours::white); g.setFont (FontOptions (18.0f)); g.drawText (s, r, Justification::centred);
    }
    static void segment (Graphics& g, Rectangle<int> r, const String& left, const String& right, bool rightOn, uint32 col)
    {
        g.setColour (Colour (0xff0d1a2e)); g.fillRoundedRectangle (r.toFloat(), r.getHeight() * 0.5f);
        auto half = r.withWidth (r.getWidth() / 2).translated (rightOn ? r.getWidth() / 2 : 0, 0).reduced (3);
        g.setColour (Colour (col)); g.fillRoundedRectangle (half.toFloat(), half.getHeight() * 0.5f);
        g.setColour (Colours::white); g.setFont (FontOptions (18.0f));
        g.drawText (left, r.withWidth (r.getWidth() / 2), Justification::centred);
        g.drawText (right, r.withTrimmedLeft (r.getWidth() / 2), Justification::centred);
    }
    static void pill (Graphics& g, Rectangle<float> r, bool on)
    {
        g.setColour (Colour (on ? 0xff25b8ff : 0xff39414e)); g.fillRoundedRectangle (r, 11);
        g.setColour (Colours::white); g.fillEllipse (on ? r.getRight() - 20 : r.getX() + 2, r.getY() + 2, 18, 18);
    }
    static void vu (Graphics& g, Rectangle<float> r, float value, const String& name)
    {
        g.setGradientFill (ColourGradient (Colour (0xfffbe3b4), r.getCentreX(), r.getBottom(), Colour (0xffe2b474), r.getX(), r.getY(), true));
        g.fillRoundedRectangle (r, 4);
        const Point<float> c (r.getCentreX(), r.getBottom() + 22);
        for (int i = 0; i <= 10; ++i)
        {
            const float a = -0.85f + i * 0.17f;
            g.setColour (i > 7 ? Colours::darkred : Colours::black);
            g.drawLine ({ c.getPointOnCircumference (98, a), c.getPointOnCircumference (i % 2 ? 105.0f : 111.0f, a) }, 1.5f);
        }
        g.setColour (Colours::black); g.setFont (FontOptions (15.0f, Font::bold));
        g.drawText (name, r.withTrimmedTop (r.getHeight() - 38).withHeight (20), Justification::centred);
        const float a = -0.85f + 1.7f * jlimit (0.0f, 1.0f, value);
        g.drawLine ({ c.getPointOnCircumference (26, a), c.getPointOnCircumference (110, a) }, 2.5f);
    }
    // posiciones de la escala dBFS dibujada en la imagen
    static float dbAt (float x)
    {
        static const float px[] = {122,246,381,501,620,726,836,943,1030,1113,1195,1276,1350,1473,1598};
        static const float db[] = {-48,-36,-30,-24,-15,-12,-9,-6,-4,-3,-2,-1,0,3,6};
        int i = 1; while (i < 14 && x > px[i]) ++i;
        return jmap (x, px[i-1], px[i], db[i-1], db[i]);
    }
    static void led (Graphics& g, int y, float level)
    {
        patch (g, { 119, y - 2, 1484, 45 }, 0xff070d1a);
        for (int x = 122; x < 1595; x += 18)
        {
            const float d = dbAt ((float) x);
            const Colour c = d < -18 ? Colour (0xff45e03a) : d < -6 ? Colour (0xffffd12e) : d < 0 ? Colour (0xffff7a1c) : Colour (0xffff2a2a);
            g.setColour (level >= d ? c : c.withAlpha (0.16f));
            g.fillRect (x, y, 13, 41);
        }
    }
    void knob (const char* id, int cx, int cy, int size)
    {
        auto* s = sliders.add (new Slider (Slider::RotaryHorizontalVerticalDrag, Slider::NoTextBox));
        add (s, id, { cx - size / 2, cy - size / 2, size, size });
    }
    // deslizadores invisibles: el dibujo lo hace paint()
    void bar (const char* id, Rectangle<int> r, Slider::SliderStyle style)
    {
        auto* s = sliders.add (new Slider (style, Slider::NoTextBox));
        if (String (id) != "iCurve") s->setAlpha (0.0f);
        add (s, id, r);
    }
    void add (Slider* s, const char* id, Rectangle<int> r)
    {
        s->setBounds (r); addAndMakeVisible (s);
        sa.add (new AudioProcessorValueTreeState::SliderAttachment (p.state, id, *s));
    }
    void click (const String& id, Rectangle<int> r)
    {
        auto* b = buttons.add (new TextButton());
        b->setAlpha (0.0f); b->setBounds (r); addAndMakeVisible (b);
        const bool radio = id == "limit" || id == "split";
        const bool value = radio && (id == "limit" ? r.getX() < 700 : r.getX() > 1300);
        b->onClick = [this, id, radio, value]
        {
            auto* par = p.state.getParameter (id);
            par->beginChangeGesture();
            par->setValueNotifyingHost (radio ? (value ? 1.0f : 0.0f) : (par->getValue() > 0.5f ? 0.0f : 1.0f));
            par->endChangeGesture();
        };
    }
    void combo (const String& id, Rectangle<int> r)
    {
        auto* c = combos.add (new ComboBox());
        c->addItemList (static_cast<AudioParameterChoice*> (p.state.getParameter (id))->choices, 1);
        c->setBounds (r); addAndMakeVisible (c);
        ca.add (new AudioProcessorValueTreeState::ComboBoxAttachment (p.state, id, *c));
    }
    void timerCallback() override
    {
        shownL = jmax (p.outL.load(), shownL - 1.2f);
        shownR = jmax (p.outR.load(), shownR - 1.2f);
        auto on = [this] (int i) { return p.v ("on" + String (i)); };
        const float amount = on (0) * p.grGate / 60 + on (1) * p.v ("pDrive") / 60 + p.grComp / 20
                           + on (3) * (p.v ("lBoost") + p.v ("lCut") + p.v ("hBoost") + p.v ("hCut")) / 40
                           + p.grDess / 30 + on (5) * p.v ("iAmt") / 250;
        glow += 0.25f * (jlimit (0.0f, 1.0f, amount) - glow);
        repaint();
    }

    Proc& p; Image skin; Look lnf; float glow = 0, shownL = -60, shownR = -60;
    OwnedArray<Slider> sliders; OwnedArray<TextButton> buttons; OwnedArray<ComboBox> combos;
    OwnedArray<AudioProcessorValueTreeState::SliderAttachment> sa;
    OwnedArray<AudioProcessorValueTreeState::ComboBoxAttachment> ca;
};

class Editor : public AudioProcessorEditor
{
public:
    explicit Editor (Proc& p) : AudioProcessorEditor (p), panel (p)
    {
        addAndMakeVisible (panel);
        panel.setTransform (AffineTransform::scale (0.75f));
        setSize (1254, 706);
    }
private:
    Panel panel;
};

AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
