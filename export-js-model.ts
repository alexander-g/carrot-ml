#! ./deno.sh run --unstable-raw-imports --unstable-bundle --allow-read=./ --allow-write=./



type CLI_Args = {
    onnxfile:  string
    modeltype: 'cells'|'treerings'
}

function parse_cli_args(): CLI_Args|Error {
    const error = new Error('export-js-model.ts <path/to/onnx> <cells|treerings>')
    if(Deno.args.length < 2)
        return error

    const arg1:string = Deno.args[1]!
    if(arg1 != 'cells' && arg1 != 'treerings')
        return error;

    return {
        onnxfile:  Deno.args[0]!,
        modeltype: arg1,
    }
}


async function check_if_binary_imports_are_available(): Promise<boolean> {
    try {
        const _:unknown = await import(import.meta.filename!, {with:{type:'bytes'}})
        return true
    } catch (e) {
        if(e instanceof TypeError)
            return false
        // else
        throw e;
    }
}

function dirname(filepath:string): string {
    return filepath.split('/').reverse().slice(1).reverse().join('/')
}



function copy_files_for_bundling(
    entrypoint: string, 
    onnxfile:   string, 
    directory:  string
): string {
    Deno.mkdirSync(directory, {recursive:true})

    const entrypoint_basename:string = entrypoint.split('/').reverse()[0]!
    const new_entrypoint:string = `${directory}/${entrypoint_basename}`
    Deno.copyFileSync(entrypoint, new_entrypoint)

    const onnxfile_basename:string = onnxfile.split('/').reverse()[0]!
    const new_onnxfile:string = `${directory}/${onnxfile_basename}`
    Deno.copyFileSync(onnxfile, new_onnxfile)

    const onnxbytes_ts_src:string = `
    export {default as onnxbytes} from './${onnxfile_basename}' with { type: "bytes" };
    `
    const onnxbytes_ts:string = `${directory}/onnxbytes.ts`
    Deno.writeTextFileSync(onnxbytes_ts, onnxbytes_ts_src)

    return new_entrypoint
}

function replace_to_binary_fn(src:string): string {
    const new_fn:string = `

var __toBinary_native = (base64) => {
  if (typeof Uint8Array.fromBase64 === "function") {
    return Uint8Array.fromBase64(base64)
    }
  else 
    return __toBinary(base64)
}
    `

    src = src.replaceAll('__toBinary(', '__toBinary_native(')
    src = src + new_fn
    return src
}


if(import.meta.main) {
    if(! await check_if_binary_imports_are_available()) {
        console.log('--unstable-raw-imports not specified or old deno version')
        Deno.exit(1)
    }

    if(!Deno.bundle) {
        console.log('--unstable-bundle not specified or old deno version')
        Deno.exit(1)
    }

    console.log('TODO: check write access before starting to bundle')

    const args:CLI_Args|Error = parse_cli_args()
    if(args instanceof Error) {
        console.log(args.message)
        Deno.exit(1)
    }


    const entrypoint:string = 
        args.modeltype == 'cells'
        ? import.meta.resolve('./src/ts/carrot-cells.ts').replace('file://','')
        : import.meta.resolve('./src/ts/carrot-treerings.ts').replace('file://','')
    
    const uuid:string = self.crypto.randomUUID()
    const directory:string = `./${dirname(args.onnxfile)}/${uuid}/`
    const new_entrypoint:string = 
        copy_files_for_bundling(entrypoint, args.onnxfile, directory)


    const output: Deno.bundle.Result = await Deno.bundle({
        entrypoints: [new_entrypoint],
        platform:    "browser",
        minify:      false,
        write:       false,
        //sourcemap:   'inline'
    })
    Deno.removeSync(directory, {recursive:true})


    if(!output.success || output.outputFiles?.length != 1) {
        console.log('Bundling failed')
        for(const error of output.errors)
            console.log(error.text, error.location, error.notes)
        Deno.exit(1)
    }

    let bundle_txt:string = output.outputFiles![0]!.text()
    bundle_txt = replace_to_binary_fn(bundle_txt)

    const outputpath: string = `${args.onnxfile}.js`
    Deno.writeTextFileSync(outputpath, bundle_txt)
    console.log(`Saved to ${outputpath}`)

    console.log('done')
}

