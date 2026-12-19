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



function copy_files_for_bundling( args: {
    sourcedir: string,
    onnxfile:  string,
}): string|Error {
    const stat:Deno.FileInfo = Deno.lstatSync(args.sourcedir)
    if(!stat.isDirectory)
        return new Error('Argument is not a directory')

    const onnxdir:string   = dirname(args.onnxfile)
    const uuid:string      = self.crypto.randomUUID()
    const targetdir:string = `./${onnxdir}/${uuid}/`
    Deno.mkdirSync(targetdir, {recursive:true})

    for(const path of Deno.readDirSync(args.sourcedir)) {
        if(path.isDirectory) 
            return new Error(`Source directory contains subfolders. Not implemented.`)

        const sourcepath = `${args.sourcedir}/${path.name}`
        const targetpath = `${targetdir}/${path.name}`
        Deno.copyFileSync(sourcepath, targetpath)
    }

    const onnxfile_basename:string = args.onnxfile.split('/').reverse()[0]!
    const new_onnxfile:string = `${targetdir}/${onnxfile_basename}`
    Deno.copyFileSync(args.onnxfile, new_onnxfile)

    const onnxbytes_ts_src:string = `
    export {default as onnxbytes} from './${onnxfile_basename}' with { type: "bytes" };
    `
    const onnxbytes_ts:string = `${targetdir}/onnxbytes.ts`
    Deno.writeTextFileSync(onnxbytes_ts, onnxbytes_ts_src)

    return targetdir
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

function _check_write_permissions(path:string):boolean {
    return Deno.permissions.querySync({name:'write', path}).state == 'granted'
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

    const args:CLI_Args|Error = parse_cli_args()
    if(args instanceof Error) {
        console.log(args.message)
        Deno.exit(1)
    }

    const onnxdir:string = dirname(args.onnxfile)
    if(!_check_write_permissions(onnxdir)) {
        console.log(`No write permissions for ${onnxdir}`)
        Deno.exit(1)
    }

    const srcdir:string = import.meta.resolve('./src/ts/').replace('file://', '')

    const bundledir:string|Error = copy_files_for_bundling({
        sourcedir: srcdir,
        onnxfile:  args.onnxfile,
    })
    if(bundledir instanceof Error) {
        console.log(bundledir.message)
        Deno.exit(1)
    }

    const entrypoint:string = 
        args.modeltype == 'cells'
        ? `${bundledir}/carrot-cells.ts`
        : `${bundledir}/carrot-treerings.ts`
    

    const output: Deno.bundle.Result = await Deno.bundle({
        entrypoints: [entrypoint],
        platform:    "browser",
        minify:      false,
        write:       false,
        //sourcemap:   'inline'
    })
    Deno.removeSync(bundledir, {recursive:true})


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

